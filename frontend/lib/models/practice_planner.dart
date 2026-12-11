import 'dart:math';

import 'package:frontend/models/learning_models.dart';

/// Exercise kinds, ordered from easiest (recognising a sign) to hardest
/// (producing signs from memory).
enum PracticeExerciseType {
  signToLetter,
  letterToSign,
  imageSigning,
  multiLetterMatching,
  letterSigning,
  wordSpelling,
}

/// How well the learner knows one letter, derived from its mastery score.
enum MasteryStage { beginner, intermediate, advanced }

class PracticeQuestion {
  const PracticeQuestion({required this.letter, required this.type});

  final LearningLetter letter;
  final PracticeExerciseType type;
}

/// Picks focused-practice questions one at a time from the learner's mastery.
///
/// - Letters with a bigger mastery gap come up more often.
/// - The exercise type follows the chosen letter's stage: recognition first,
///   then signing with the image as a guide, then signing from memory.
/// - Results are applied locally as the session goes, so a letter moves up
///   (or back down) a stage without waiting for the next session.
/// - A letter with a maxed-out score still needs to be spelled correctly in
///   [masterySpelledWords] words (the final test), so it gets word spelling.
class PracticePlanner {
  PracticePlanner({
    required List<LetterMastery> letters,
    required this.masteryThreshold,
    this.masterySpelledWords = LearningConfig.defaultMasterySpelledWords,
    this.hasSpellingWords = false,
    this.spellableLetterIds = const {},
    Map<String, int> wordsSpelledByLetterId = const {},
    Random? random,
  }) : assert(letters.isNotEmpty),
       assert(masteryThreshold > 0),
       letters = List.unmodifiable(letters.map((item) => item.letter)),
       _scores = {
         for (final item in letters) item.letter.id: item.progress.masteryScore,
       },
       _wordsSpelled = {
         ...wordsSpelledByLetterId,
         for (final item in letters) item.letter.id: item.progress.wordsSpelled,
       },
       _random = random ?? Random();

  final List<LearningLetter> letters;
  final int masteryThreshold;
  final int masterySpelledWords;
  final bool hasSpellingWords;

  /// Letters that appear in at least one spellable word: only those can
  /// take the word-spelling final test.
  final Set<String> spellableLetterIds;
  final Map<String, int> _scores;
  final Map<String, int> _wordsSpelled;
  final Random _random;
  PracticeQuestion? _previous;

  static const _exercisesByStage = {
    MasteryStage.beginner: [
      PracticeExerciseType.signToLetter,
      PracticeExerciseType.letterToSign,
      PracticeExerciseType.imageSigning,
    ],
    MasteryStage.intermediate: [
      PracticeExerciseType.letterToSign,
      PracticeExerciseType.imageSigning,
      PracticeExerciseType.multiLetterMatching,
      PracticeExerciseType.letterSigning,
    ],
    MasteryStage.advanced: [
      PracticeExerciseType.multiLetterMatching,
      PracticeExerciseType.letterSigning,
      PracticeExerciseType.wordSpelling,
    ],
  };

  static MasteryStage stageFor(int score, int threshold) {
    final ratio = score / threshold;
    if (ratio < 1 / 3) return MasteryStage.beginner;
    if (ratio < 2 / 3) return MasteryStage.intermediate;
    return MasteryStage.advanced;
  }

  int scoreOf(String letterId) => _scores[letterId] ?? 0;

  int wordsSpelledOf(String letterId) => _wordsSpelled[letterId] ?? 0;

  /// Score is maxed but the word-spelling final test isn't passed yet, and a
  /// word containing the letter is available to take it.
  bool awaitsSpellingTest(String letterId) =>
      spellableLetterIds.contains(letterId) &&
      scoreOf(letterId) >= masteryThreshold &&
      wordsSpelledOf(letterId) < masterySpelledWords;

  MasteryStage stageOf(String letterId) =>
      stageFor(scoreOf(letterId), masteryThreshold);

  bool get _canMatch =>
      letters
          .map((letter) => letter.character.trim().toUpperCase())
          .toSet()
          .length >
      1;

  /// Applies one result the same way the server does (+1 / -1, clamped).
  void recordResult(String letterId, bool isCorrect) {
    if (!_scores.containsKey(letterId)) return;
    final score = _scores[letterId]!;
    _scores[letterId] = isCorrect
        ? min(score + 1, masteryThreshold)
        : max(score - 1, 0);
  }

  /// Counts a correctly spelled word toward each of its letters' final test.
  void recordSpelledWord(Iterable<String> letterIds) {
    for (final id in letterIds.toSet()) {
      _wordsSpelled[id] = (_wordsSpelled[id] ?? 0) + 1;
    }
  }

  PracticeQuestion next() {
    final letter = _pickLetter();
    final question = PracticeQuestion(letter: letter, type: _pickType(letter));
    _previous = question;
    return question;
  }

  LearningLetter _pickLetter() {
    var pool = letters;
    if (pool.length > 1 && _previous != null) {
      pool = pool.where((letter) => letter.id != _previous!.letter.id).toList();
    }
    // Weight = gap + 1, so mastered letters still show up now and then.
    // Letters waiting on their spelling test count as one step from mastery.
    final weights = [
      for (final letter in pool)
        masteryThreshold -
            scoreOf(letter.id) +
            1 +
            (awaitsSpellingTest(letter.id) ? 1 : 0),
    ];
    var roll = _random.nextInt(weights.reduce((a, b) => a + b));
    for (var i = 0; i < pool.length; i++) {
      roll -= weights[i];
      if (roll < 0) return pool[i];
    }
    return pool.last;
  }

  PracticeExerciseType _pickType(LearningLetter letter) {
    if (awaitsSpellingTest(letter.id)) {
      return PracticeExerciseType.wordSpelling;
    }
    var pool = _exercisesByStage[stageOf(letter.id)]!
        .where(
          (type) =>
              (type != PracticeExerciseType.multiLetterMatching || _canMatch) &&
              (type != PracticeExerciseType.wordSpelling || hasSpellingWords),
        )
        .toList();
    if (pool.length > 1 && _previous != null) {
      pool = pool.where((type) => type != _previous!.type).toList();
    }
    return pool[_random.nextInt(pool.length)];
  }
}
