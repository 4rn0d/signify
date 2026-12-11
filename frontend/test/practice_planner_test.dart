import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/models/learning_models.dart';
import 'package:frontend/models/practice_planner.dart';

const _threshold = 9;

void main() {
  test('stage follows the mastery ratio', () {
    expect(PracticePlanner.stageFor(0, 9), MasteryStage.beginner);
    expect(PracticePlanner.stageFor(2, 9), MasteryStage.beginner);
    expect(PracticePlanner.stageFor(3, 9), MasteryStage.intermediate);
    expect(PracticePlanner.stageFor(5, 9), MasteryStage.intermediate);
    expect(PracticePlanner.stageFor(6, 9), MasteryStage.advanced);
    expect(PracticePlanner.stageFor(9, 9), MasteryStage.advanced);
  });

  test('exercise type depends on the chosen letter stage', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', 0), _mastery('B', 8)],
      masteryThreshold: _threshold,
      hasSpellingWords: true,
      random: Random(3),
    );
    const beginnerTypes = {
      PracticeExerciseType.signToLetter,
      PracticeExerciseType.letterToSign,
      PracticeExerciseType.imageSigning,
    };
    const advancedTypes = {
      PracticeExerciseType.multiLetterMatching,
      PracticeExerciseType.letterSigning,
      PracticeExerciseType.wordSpelling,
    };

    // No results recorded, so stages stay fixed.
    for (var i = 0; i < 200; i++) {
      final question = planner.next();
      expect(
        question.letter.id == 'A' ? beginnerTypes : advancedTypes,
        contains(question.type),
      );
    }
  });

  test('weaker letters come up more often, never twice in a row', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', 0), _mastery('B', 8), _mastery('C', 8)],
      masteryThreshold: _threshold,
      random: Random(7),
    );
    final counts = <String, int>{};
    String? previous;
    for (var i = 0; i < 600; i++) {
      final question = planner.next();
      expect(question.letter.id, isNot(previous));
      previous = question.letter.id;
      counts.update(question.letter.id, (n) => n + 1, ifAbsent: () => 1);
    }
    expect(counts['A']!, greaterThan(counts['B']! * 1.5));
    expect(counts['A']!, greaterThan(counts['C']! * 1.5));
  });

  test('the same exercise type is not repeated back to back', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', 0), _mastery('B', 0)],
      masteryThreshold: _threshold,
      random: Random(1),
    );
    var previous = planner.next().type;
    for (var i = 0; i < 100; i++) {
      final type = planner.next().type;
      expect(type, isNot(previous));
      previous = type;
    }
  });

  test('unavailable exercises are never picked', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', 9)],
      masteryThreshold: _threshold,
      random: Random(1),
    );
    for (var i = 0; i < 50; i++) {
      expect(planner.next().type, PracticeExerciseType.letterSigning);
    }
  });

  test('a maxed letter gets word spelling until it passes the final test', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', _threshold), _mastery('B', 0)],
      masteryThreshold: _threshold,
      masterySpelledWords: 2,
      hasSpellingWords: true,
      spellableLetterIds: const {'A'},
      random: Random(1),
    );
    expect(planner.awaitsSpellingTest('A'), isTrue);
    for (var i = 0; i < 50; i++) {
      final question = planner.next();
      if (question.letter.id == 'A') {
        expect(question.type, PracticeExerciseType.wordSpelling);
      }
    }
    planner.recordSpelledWord(['A', 'A', 'B']);
    expect(planner.wordsSpelledOf('A'), 1);
    planner.recordSpelledWord(['A']);
    expect(planner.awaitsSpellingTest('A'), isFalse);
  });

  test('results move a letter between stages during the session', () {
    final planner = PracticePlanner(
      letters: [_mastery('A', 2)],
      masteryThreshold: _threshold,
    );
    expect(planner.stageOf('A'), MasteryStage.beginner);
    planner.recordResult('A', true);
    expect(planner.stageOf('A'), MasteryStage.intermediate);
    planner.recordResult('A', false);
    planner.recordResult('A', false);
    planner.recordResult('A', false);
    planner.recordResult('A', false);
    expect(planner.scoreOf('A'), 0);
    for (var i = 0; i < 20; i++) {
      planner.recordResult('A', true);
    }
    expect(planner.scoreOf('A'), _threshold);
    planner.recordResult('unknown', true);
    expect(planner.scoreOf('unknown'), 0);
  });
}

LetterMastery _mastery(String character, int score) => LetterMastery(
  letter: LearningLetter(
    id: character,
    character: character,
    order: character.codeUnitAt(0) - 64,
    language: 'ASL',
    imagePath: 'assets/asl-signs/$character.png',
    videoPath: null,
    isActive: true,
  ),
  progress: LetterProgress(
    masteryScore: score,
    totalAttempts: score,
    correctAttempts: score,
    incorrectAttempts: 0,
  ),
  masteryGap: _threshold - score,
);
