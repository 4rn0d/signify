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
class PracticePlanner {
  PracticePlanner({
    required List<LetterMastery> letters,
    required this.masteryThreshold,
    this.hasSpellingWords = false,
    Random? random,
  }) : assert(letters.isNotEmpty),
       assert(masteryThreshold > 0),
       letters = List.unmodifiable(letters.map((item) => item.letter)),
       _scores = {
         for (final item in letters) item.letter.id: item.progress.masteryScore,
       },
       _random = random ?? Random();

  final List<LearningLetter> letters;
  final int masteryThreshold;
  final bool hasSpellingWords;
  final Map<String, int> _scores;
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
    final weights = [
      for (final letter in pool) masteryThreshold - scoreOf(letter.id) + 1,
    ];
    var roll = _random.nextInt(weights.reduce((a, b) => a + b));
    for (var i = 0; i < pool.length; i++) {
      roll -= weights[i];
      if (roll < 0) return pool[i];
    }
    return pool.last;
  }

  PracticeExerciseType _pickType(LearningLetter letter) {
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
