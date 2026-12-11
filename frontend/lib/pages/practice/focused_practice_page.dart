import 'dart:async';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:frontend/exercises/exercise.dart';
import 'package:frontend/exercises/exercise_widgets.dart';
import 'package:frontend/exercises/multi_letter_matching_exercise.dart';
import 'package:frontend/exercises/sign_choice_exercise.dart';
import 'package:frontend/exercises/sign_signing_exercise.dart';
import 'package:frontend/exercises/word_spelling_exercise.dart';
import 'package:frontend/models/learning_models.dart';
import 'package:frontend/models/practice_planner.dart';
import 'package:frontend/pages/practice/practice_question_page.dart';
import 'package:frontend/services/audio_settings_service.dart';
import 'package:frontend/services/auth_service.dart';
import 'package:frontend/services/learning_service.dart';
import 'package:frontend/widgets/gragas_avatar.dart';
import 'package:frontend/widgets/liquid_progress_bar.dart';

class FocusedPracticePage extends StatefulWidget {
  const FocusedPracticePage({
    required this.letters,
    required this.masteryThreshold,
    this.masterySpelledWords = LearningConfig.defaultMasterySpelledWords,
    this.wordsSpelledByLetterId = const {},
    this.words = const [],
    this.learningService,
    this.soundSettings,
    this.random,
    this.mascotBuilder,
    this.walkthroughTargetKey,
    super.key,
  }) : assert(letters.length > 0);

  /// The letters to practice with the learner's current mastery of each.
  final List<LetterMastery> letters;
  final int masteryThreshold;
  final int masterySpelledWords;

  /// Spelled-word count of every letter, to pick words that test the
  /// letters that need it most.
  final Map<String, int> wordsSpelledByLetterId;
  final List<LearningWord> words;
  final LearningService? learningService;
  final SoundSettingsController? soundSettings;
  final Random? random;

  /// Builds the mascot shown beside the camera. Defaults to [GragasAvatar];
  /// tests swap it out because the Flame game loop never settles.
  final Widget Function(GragasAnimation animation, int trigger)? mascotBuilder;
  final GlobalKey? walkthroughTargetKey;

  @override
  State<FocusedPracticePage> createState() => _FocusedPracticePageState();
}

class _FocusedPracticePageState extends State<FocusedPracticePage> {
  static const _questionCount = 10;
  static const _alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

  late final Random _random = widget.random ?? Random();
  late final List<LearningLetter> _letters;
  late final List<LearningWord> _spellingWords;
  late final PracticePlanner _planner;
  late PracticeQuestion _current;
  LearningWord? _word;

  /// Words already spelled this session, not offered again while others are.
  final Set<String> _usedWordIds = {};
  late List<String> _choiceOptions;
  String? _selectedChoice;
  late List<String> _matchingSignLetters;
  late List<String> _matchingLetterOptions;
  late List<String?> _matchingAnswers;
  int? _selectedMatchingSignIndex;
  String? _selectedMatchingLetter;
  int? _incorrectMatchingSignIndex;
  String? _incorrectMatchingLetter;
  String? _matchingFeedback;
  Timer? _matchingErrorTimer;
  int _questionIndex = 0;
  int _score = 0;
  int _xpEarned = 0;

  /// Questions shown as filled in the progress barrel. A correct answer only
  /// fills it when its XP toast appears, so the two land together.
  int _filledQuestions = 0;

  /// Bumped each time XP is awarded, to pop the "+XP" label by the barrel.
  int _xpGains = 0;
  int _gragasCheers = 0;
  bool? _isCorrect;
  String? _feedback;
  bool _saving = false;
  bool _finished = false;
  final _attemptsByLetter =
      <String, ({String character, int correct, int total})>{};

  SoundSettingsController get _soundSettings =>
      widget.soundSettings ?? AudioSettingsService.instance;

  LearningLetter get _currentLetter => _current.letter;
  PracticeExerciseType get _exerciseType => _current.type;
  LearningWord get _currentWord => _word!;

  Widget get _gragas {
    final animation = _gragasCheers == 0
        ? GragasAnimation.idle
        : GragasAnimation.drinkBarrel;
    return KeyedSubtree(
      key: const ValueKey('practice-gragas'),
      child:
          widget.mascotBuilder?.call(animation, _gragasCheers) ??
          GragasAvatar(animation: animation, animationTrigger: _gragasCheers),
    );
  }

  Exercise get _currentExercise {
    final character = _currentLetter.character.trim().toUpperCase();
    return switch (_exerciseType) {
      PracticeExerciseType.imageSigning => SignSigningExercise(
        letter: character,
        type: SignSigningType.image,
        onResult: _onCameraResult,
        companion: _gragas,
      ),
      PracticeExerciseType.letterSigning => SignSigningExercise(
        letter: character,
        type: SignSigningType.letter,
        onResult: _onCameraResult,
        companion: _gragas,
      ),
      PracticeExerciseType.signToLetter => SignChoiceExercise(
        targetLetter: character,
        options: _choiceOptions,
        type: SignChoiceType.signToLetter,
        selectedOption: _selectedChoice,
        answered: _isCorrect != null,
        onOptionSelected: _onChoiceSelected,
      ),
      PracticeExerciseType.letterToSign => SignChoiceExercise(
        targetLetter: character,
        options: _choiceOptions,
        type: SignChoiceType.letterToSign,
        selectedOption: _selectedChoice,
        answered: _isCorrect != null,
        onOptionSelected: _onChoiceSelected,
      ),
      PracticeExerciseType.wordSpelling => WordSpellingExercise(
        // A fresh session per question, even when the same word comes back.
        key: ValueKey('word-spelling-$_questionIndex'),
        word: _currentWord.text,
        letters: _wordLetters(_currentWord),
        onResult: _onWordResult,
        companion: _gragas,
      ),
      PracticeExerciseType.multiLetterMatching => MultiLetterMatchingExercise(
        signLetters: _matchingSignLetters,
        letterOptions: _matchingLetterOptions,
        selectedAnswers: _matchingAnswers,
        selectedSignIndex: _selectedMatchingSignIndex,
        selectedLetter: _selectedMatchingLetter,
        incorrectSignIndex: _incorrectMatchingSignIndex,
        incorrectLetter: _incorrectMatchingLetter,
        feedback: _matchingFeedback,
        answered: _isCorrect != null,
        onSignSelected: _onMatchingSignSelected,
        onLetterSelected: _onMatchingLetterSelected,
      ),
    };
  }

  @override
  void initState() {
    super.initState();
    _letters = widget.letters
        .map((item) => item.letter)
        .toList(growable: false);
    _spellingWords = widget.words
        .where(
          (word) =>
              _wordLetters(word).isNotEmpty &&
              _wordLetters(word).length == word.letterIds.length,
        )
        .toList(growable: false);
    if (kDebugMode) {
      debugPrint(
        '[spelling] page got ${widget.words.length} eligible words, '
        '${_spellingWords.length} usable; block letters: '
        '${widget.letters.map((e) => '${e.letter.id}=${e.progress.masteryScore}'
            '/${e.progress.wordsSpelled}w').join(', ')}',
      );
    }
    _planner = PracticePlanner(
      letters: widget.letters,
      masteryThreshold: widget.masteryThreshold,
      masterySpelledWords: widget.masterySpelledWords,
      wordsSpelledByLetterId: widget.wordsSpelledByLetterId,
      hasSpellingWords: _spellingWords.isNotEmpty,
      spellableLetterIds: {
        for (final word in _spellingWords) ...word.letterIds,
      },
      random: _random,
    );
    _loadNextQuestion();
  }

  void _loadNextQuestion() {
    _current = _planner.next();
    _isCorrect = null;
    _feedback = null;
    _prepareChoiceOptions();
    if (_exerciseType == PracticeExerciseType.multiLetterMatching) {
      _prepareMatching();
    }
    if (_exerciseType == PracticeExerciseType.wordSpelling) {
      _word = _pickWord();
      _usedWordIds.add(_word!.id);
    }
  }

  /// A word containing the letter being practiced, chosen to test the
  /// letters that still need it most: each of its letters short of
  /// [FocusedPracticePage.masterySpelledWords] adds how many words it still
  /// needs, so untested letters weigh most. Ties are random, and words
  /// already spelled this session come last.
  LearningWord _pickWord() {
    final withLetter = _spellingWords
        .where((word) => word.letterIds.contains(_currentLetter.id))
        .toList();
    final pool = withLetter.isNotEmpty ? withLetter : _spellingWords;
    final fresh = pool
        .where((word) => !_usedWordIds.contains(word.id))
        .toList();
    final candidates = fresh.isNotEmpty ? fresh : pool;

    int value(LearningWord word) => word.letterIds.toSet().fold(
      0,
      (total, id) =>
          total +
          max(0, widget.masterySpelledWords - _planner.wordsSpelledOf(id)),
    );
    final best = candidates.map(value).reduce(max);
    final top = candidates.where((word) => value(word) == best).toList();
    return top[_random.nextInt(top.length)];
  }

  /// Mirrors a saved result in the planner so later questions adapt, and
  /// tallies it for the results page.
  void _recordLocally(Iterable<LetterAttemptResult> results) {
    for (final result in results) {
      _planner.recordResult(result.letterId, result.isCorrect);
      final tally =
          _attemptsByLetter[result.letterId] ??
          (character: _characterFor(result.letterId), correct: 0, total: 0);
      _attemptsByLetter[result.letterId] = (
        character: tally.character,
        correct: tally.correct + (result.isCorrect ? 1 : 0),
        total: tally.total + 1,
      );
    }
  }

  String _characterFor(String letterId) {
    for (final letter in _letters) {
      if (letter.id == letterId) return letter.character.trim().toUpperCase();
    }
    // Spelling can use letters outside the block; read it from the word.
    final word = _word;
    if (word != null) {
      final index = word.letterIds.indexOf(letterId);
      final characters = _wordLetters(word);
      if (index >= 0 && index < characters.length) return characters[index];
    }
    return letterId.toUpperCase();
  }

  List<LetterSessionResult> get _sessionLetterResults {
    final before = {
      for (final item in widget.letters)
        item.letter.id: item.progress.masteryScore,
    };
    return [
      for (final MapEntry(key: id, value: tally) in _attemptsByLetter.entries)
        LetterSessionResult(
          character: tally.character,
          correct: tally.correct,
          attempts: tally.total,
          masteryBefore: before[id],
          masteryAfter: before.containsKey(id) ? _planner.scoreOf(id) : null,
        ),
    ]..sort((a, b) => a.character.compareTo(b.character));
  }

  @override
  void dispose() {
    _matchingErrorTimer?.cancel();
    super.dispose();
  }

  List<String> _wordLetters(LearningWord word) => word.normalizedText
      .toUpperCase()
      .split('')
      .where(_alphabet.contains)
      .toList(growable: false);

  void _prepareMatching() {
    final target = _currentLetter.character.trim().toUpperCase();
    final distractors =
        _letters
            .map((letter) => letter.character.trim().toUpperCase())
            .toSet()
            .where((letter) => letter != target)
            .toList()
          ..remove(target)
          ..shuffle(_random);
    _matchingSignLetters = [target, ...distractors.take(3)]..shuffle(_random);
    _matchingLetterOptions = [..._matchingSignLetters]..shuffle(_random);
    _matchingAnswers = List<String?>.filled(_matchingSignLetters.length, null);
    _selectedMatchingSignIndex = null;
    _selectedMatchingLetter = null;
    _incorrectMatchingSignIndex = null;
    _incorrectMatchingLetter = null;
    _matchingFeedback = null;
  }

  String _feedbackMessage(bool isCorrect) {
    if (isCorrect) return 'Correct!';

    return switch (_exerciseType) {
      PracticeExerciseType.imageSigning ||
      PracticeExerciseType.letterSigning ||
      PracticeExerciseType.signToLetter ||
      PracticeExerciseType.letterToSign =>
        'Not quite. Review the sign and try again.',
      PracticeExerciseType.wordSpelling =>
        'Not quite. Practice spelling each letter in the word.',
      PracticeExerciseType.multiLetterMatching =>
        'Some signs were matched to the wrong letter.',
    };
  }

  void _onMatchingSignSelected(int index) {
    if (_isCorrect != null) return;
    final selectedLetter = _selectedMatchingLetter;
    if (selectedLetter != null) {
      unawaited(_matchPair(index, selectedLetter));
      return;
    }

    _matchingErrorTimer?.cancel();
    setState(() {
      _selectedMatchingSignIndex = index;
      _incorrectMatchingSignIndex = null;
      _incorrectMatchingLetter = null;
      _matchingFeedback = null;
    });
  }

  Future<void> _onMatchingLetterSelected(String letter) async {
    final selectedIndex = _selectedMatchingSignIndex;
    if (_isCorrect != null) return;
    if (selectedIndex != null) {
      await _matchPair(selectedIndex, letter);
      return;
    }

    _matchingErrorTimer?.cancel();
    setState(() {
      _selectedMatchingLetter = letter;
      _selectedMatchingSignIndex = null;
      _incorrectMatchingSignIndex = null;
      _incorrectMatchingLetter = null;
      _matchingFeedback = null;
    });
  }

  Future<void> _matchPair(int signIndex, String letter) async {
    _matchingErrorTimer?.cancel();
    if (_matchingSignLetters[signIndex] != letter) {
      unawaited(_soundSettings.playSoundEffect(SoundEffect.mistake));
      setState(() {
        _selectedMatchingSignIndex = null;
        _selectedMatchingLetter = null;
        _incorrectMatchingSignIndex = signIndex;
        _incorrectMatchingLetter = letter;
        _matchingFeedback = 'Not a match. Try another pair.';
      });
      _matchingErrorTimer = Timer(const Duration(milliseconds: 700), () {
        if (!mounted ||
            _incorrectMatchingSignIndex != signIndex ||
            _incorrectMatchingLetter != letter) {
          return;
        }
        setState(() {
          _incorrectMatchingSignIndex = null;
          _incorrectMatchingLetter = null;
          _matchingFeedback = null;
        });
      });
      return;
    }

    final answers = [..._matchingAnswers];
    answers[signIndex] = letter;
    setState(() {
      _matchingAnswers[signIndex] = letter;
      _selectedMatchingSignIndex = null;
      _selectedMatchingLetter = null;
      _incorrectMatchingSignIndex = null;
      _incorrectMatchingLetter = null;
      _matchingFeedback = 'Correct match!';
    });
    if (answers.every((answer) => answer != null)) {
      await _selectAnswer(true);
    }
  }

  Future<void> _selectAnswer(
    bool isCorrect, {
    List<bool>? spellingResults,
  }) async {
    if (_isCorrect != null) return;
    unawaited(
      _soundSettings.playSoundEffect(
        isCorrect ? SoundEffect.success : SoundEffect.mistake,
      ),
    );
    setState(() {
      _isCorrect = isCorrect;
      _feedback = _feedbackMessage(isCorrect);
      if (isCorrect) {
        _score++;
        _gragasCheers++;
      }
    });

    final letterResults = _letterResults(isCorrect, spellingResults);
    _recordLocally(letterResults);
    if (_exerciseType == PracticeExerciseType.wordSpelling &&
        letterResults.isNotEmpty &&
        letterResults.every((result) => result.isCorrect)) {
      _planner.recordSpelledWord(letterResults.map((r) => r.letterId));
    }

    final uid = AuthService().currentUser?.uid;
    // No XP toast will show for these, so fill the barrel right away.
    if (!isCorrect || uid == null) setState(() => _filledQuestions++);
    if (uid == null) return;

    setState(() => _saving = true);
    try {
      final learningService = widget.learningService ?? LearningService();
      switch (_exerciseType) {
        case PracticeExerciseType.imageSigning:
        case PracticeExerciseType.letterSigning:
        case PracticeExerciseType.signToLetter:
        case PracticeExerciseType.letterToSign:
          await learningService.recordLetterAttempt(
            uid: uid,
            exerciseType: 'focused_practice_${_exerciseType.name}',
            letterId: _currentLetter.id,
            isCorrect: isCorrect,
          );
        case PracticeExerciseType.wordSpelling:
          await learningService.recordSpellingAttempt(
            uid: uid,
            wordId: _currentWord.id,
            letterResults: letterResults,
          );
        case PracticeExerciseType.multiLetterMatching:
          await learningService.recordLetterMatchingAttempt(
            uid: uid,
            letterResults: letterResults,
          );
      }
      if (isCorrect && mounted) {
        setState(() {
          _xpEarned += LearningService.xpPerCorrectExercise;
          _filledQuestions++;
          _xpGains++;
        });
      }
    } catch (error) {
      if (!mounted) return;
      if (isCorrect) setState(() => _filledQuestions++);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not save practice progress: $error')),
      );
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  List<LetterAttemptResult> _letterResults(
    bool isCorrect,
    List<bool>? spellingResults,
  ) {
    switch (_exerciseType) {
      case PracticeExerciseType.imageSigning:
      case PracticeExerciseType.letterSigning:
      case PracticeExerciseType.signToLetter:
      case PracticeExerciseType.letterToSign:
        return [
          LetterAttemptResult(
            letterId: _currentLetter.id,
            isCorrect: isCorrect,
          ),
        ];
      case PracticeExerciseType.wordSpelling:
        final results =
            spellingResults ??
            List<bool>.filled(_currentWord.letterIds.length, isCorrect);
        return [
          for (
            var index = 0;
            index < _currentWord.letterIds.length && index < results.length;
            index++
          )
            LetterAttemptResult(
              letterId: _currentWord.letterIds[index],
              isCorrect: results[index],
            ),
        ];
      case PracticeExerciseType.multiLetterMatching:
        final letterIdByCharacter = {
          for (final letter in _letters)
            letter.character.trim().toUpperCase(): letter.id,
        };
        return [
          for (var index = 0; index < _matchingSignLetters.length; index++)
            LetterAttemptResult(
              letterId: letterIdByCharacter[_matchingSignLetters[index]]!,
              isCorrect: _matchingAnswers[index] == _matchingSignLetters[index],
            ),
        ];
    }
  }

  void _advance() {
    if (_isCorrect == null || _saving) return;
    ScaffoldMessenger.of(context).hideCurrentSnackBar();
    if (_questionIndex == _questionCount - 1) {
      setState(() => _finished = true);
      return;
    }
    setState(() {
      _questionIndex++;
      _loadNextQuestion();
    });
  }

  Future<void> _onCameraResult(bool signCompleted) async {
    await _selectAnswer(signCompleted);
  }

  void _prepareChoiceOptions() {
    final target = _currentLetter.character.trim().toUpperCase();
    final distractors =
        _alphabet.split('').where((letter) => letter != target).toList()
          ..shuffle(_random);
    _choiceOptions = [target, ...distractors.take(3)]..shuffle(_random);
    _selectedChoice = null;
  }

  void _onChoiceSelected(String choice) {
    if (_isCorrect != null) return;
    setState(() => _selectedChoice = choice);
    unawaited(
      _selectAnswer(choice == _currentLetter.character.trim().toUpperCase()),
    );
  }

  Future<void> _onWordResult(List<bool> letterResults) async {
    final isCorrect =
        letterResults.length == _wordLetters(_currentWord).length &&
        letterResults.every((result) => result);
    await _selectAnswer(isCorrect, spellingResults: letterResults);
  }

  @override
  Widget build(BuildContext context) {
    if (!_finished) {
      return PracticeQuestionPage(
        title: 'Focused practice',
        questionNumber: _questionIndex + 1,
        progress: _filledQuestions / _questionCount,
        xpGain: LearningService.xpPerCorrectExercise,
        xpGainTrigger: _xpGains,
        questionCount: _questionCount,
        score: _score,
        questionContent: _currentExercise,
        walkthroughTargetKey: widget.walkthroughTargetKey,
        answered: _isCorrect != null,
        isCorrect: _isCorrect ?? false,
        feedback: _feedback ?? '',
        saving: _saving,
        canConfirm: false,
        confirmLabel: _exerciseType == PracticeExerciseType.multiLetterMatching
            ? '${_matchingAnswers.where((answer) => answer != null).length} / '
                  '${_matchingAnswers.length} matched'
            : 'Camera exercise',
        continueLabel: _questionIndex == _questionCount - 1
            ? 'Finish practice'
            : 'Continue',
        onContinue: _advance,
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('Focused practice')),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 620),
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(24),
              child: _PracticeComplete(
                score: _score,
                xpEarned: _xpEarned,
                letters: _sessionLetterResults,
                masteryThreshold: widget.masteryThreshold,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PracticeComplete extends StatelessWidget {
  const _PracticeComplete({
    required this.score,
    required this.xpEarned,
    required this.letters,
    required this.masteryThreshold,
  });

  final int score;
  final int xpEarned;
  final List<LetterSessionResult> letters;
  final int masteryThreshold;

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        const Icon(Icons.emoji_events_outlined, size: 64),
        const SizedBox(height: 16),
        Text(
          'Practice complete!',
          style: Theme.of(context).textTheme.headlineSmall,
        ),
        const SizedBox(height: 8),
        Text('You got $score out of 10 right.'),
        const SizedBox(height: 8),
        Text(
          '+$xpEarned XP',
          style: Theme.of(context).textTheme.titleMedium?.copyWith(
            color: Theme.of(context).colorScheme.primary,
            fontWeight: FontWeight.bold,
          ),
        ),
        if (letters.isNotEmpty) ...[
          const SizedBox(height: 24),
          _LetterProgression(
            letters: letters,
            masteryThreshold: masteryThreshold,
          ),
        ],
        const SizedBox(height: 24),
        FilledButton(
          onPressed: withUiPop(() => Navigator.of(context).pop()),
          child: const Text('Done'),
        ),
      ],
    );
  }
}

/// One letter's outcome over a practice session.
class LetterSessionResult {
  const LetterSessionResult({
    required this.character,
    required this.correct,
    required this.attempts,
    this.masteryBefore,
    this.masteryAfter,
  });

  final String character;
  final int correct;
  final int attempts;

  /// Null for letters outside the practice block (e.g. from a spelled word),
  /// whose mastery wasn't loaded.
  final int? masteryBefore;
  final int? masteryAfter;
}

class _LetterProgression extends StatelessWidget {
  const _LetterProgression({
    required this.letters,
    required this.masteryThreshold,
  });

  final List<LetterSessionResult> letters;
  final int masteryThreshold;

  @override
  Widget build(BuildContext context) {
    return Card(
      key: const ValueKey('letter-progression'),
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Letters practiced',
              style: Theme.of(
                context,
              ).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 12),
            for (final (index, letter) in letters.indexed) ...[
              if (index > 0) const SizedBox(height: 12),
              _LetterProgressRow(
                letter: letter,
                masteryThreshold: masteryThreshold,
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _LetterProgressRow extends StatelessWidget {
  const _LetterProgressRow({
    required this.letter,
    required this.masteryThreshold,
  });

  final LetterSessionResult letter;
  final int masteryThreshold;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final before = letter.masteryBefore;
    final after = letter.masteryAfter;
    final change = before == null || after == null ? null : after - before;

    return Row(
      key: ValueKey('letter-progress-${letter.character}'),
      children: [
        Container(
          width: 44,
          height: 44,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: colors.primary,
            borderRadius: BorderRadius.circular(8),
          ),
          child: Text(
            letter.character,
            style: theme.textTheme.titleLarge?.copyWith(
              color: colors.onPrimary,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Text(
                    after == null
                        ? 'Practiced in a word'
                        : 'Mastery $after / $masteryThreshold',
                    style: theme.textTheme.labelLarge,
                  ),
                  if (change != null) ...[
                    const SizedBox(width: 8),
                    _MasteryChange(change: change),
                  ],
                  const Spacer(),
                  Text(
                    '${letter.correct} / ${letter.attempts} correct',
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
              if (before != null && after != null) ...[
                const SizedBox(height: 6),
                // Flows from the starting mastery to where it ended.
                LiquidProgressBar(
                  initialValue: before / masteryThreshold,
                  value: after / masteryThreshold,
                  height: 10,
                  semanticsLabel: 'Mastery of ${letter.character}',
                ),
              ],
            ],
          ),
        ),
      ],
    );
  }
}

class _MasteryChange extends StatelessWidget {
  const _MasteryChange({required this.change});

  final int change;

  @override
  Widget build(BuildContext context) {
    final color = change > 0
        ? practiceCorrectColor
        : change < 0
        ? practiceIncorrectColor
        : Theme.of(context).colorScheme.onSurfaceVariant;
    return Text(
      change > 0 ? '+$change' : '$change',
      style: Theme.of(context).textTheme.labelLarge?.copyWith(
        color: color,
        fontWeight: FontWeight.bold,
      ),
    );
  }
}
