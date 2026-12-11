import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/exercises/multi_letter_matching_exercise.dart';
import 'package:frontend/exercises/sign_choice_exercise.dart';
import 'package:frontend/exercises/sign_recognition_exercise.dart';
import 'package:frontend/exercises/sign_signing_exercise.dart';
import 'package:frontend/exercises/word_spelling_exercise.dart';
import 'package:frontend/models/learning_models.dart';
import 'package:frontend/pages/practice/focused_practice_page.dart';
import 'package:frontend/services/audio_settings_service.dart';
import 'package:frontend/widgets/barrel_progress.dart';

class _FakeSoundSettingsController extends ChangeNotifier
    implements SoundSettingsController {
  @override
  double musicVolume = 0.5;

  @override
  double soundEffectsVolume = 0.7;

  @override
  String? playbackError;

  final List<SoundEffect> effects = [];

  @override
  Future<void> startMusic() async {}

  @override
  Future<void> setMusicVolume(double volume) async {
    musicVolume = volume;
    notifyListeners();
  }

  @override
  Future<void> playSoundEffect(SoundEffect effect) async {
    effects.add(effect);
  }

  @override
  void setSoundEffectsVolume(double volume) {
    soundEffectsVolume = volume;
    notifyListeners();
  }
}

void main() {
  Future<_FakeSoundSettingsController> pumpPractice(
    WidgetTester tester, {
    required List<LetterMastery> letters,
    List<LearningWord> words = const [],
    int seed = 1,
  }) async {
    debugDefaultTargetPlatformOverride = TargetPlatform.linux;
    tester.view.physicalSize = const Size(1200, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final soundSettings = _FakeSoundSettingsController();
    await tester.pumpWidget(
      MaterialApp(
        home: FocusedPracticePage(
          key: ValueKey(seed),
          letters: letters,
          masteryThreshold: _threshold,
          words: words,
          soundSettings: soundSettings,
          random: Random(seed),
          mascotBuilder: (animation, trigger) =>
              Text('Gragas ${animation.name} $trigger'),
        ),
      ),
    );
    await tester.pumpAndSettle();
    return soundSettings;
  }

  Future<void> completeCameraExercise(WidgetTester tester) async {
    while (find.text('Correct!').evaluate().isEmpty) {
      await tester.tap(find.text("Can't open camera right now."));
      await tester.pumpAndSettle();
    }
  }

  Future<void> completeChoiceExercise(WidgetTester tester) async {
    final exercise = tester.widget<SignChoiceExercise>(
      find.byType(SignChoiceExercise),
    );
    expect(exercise.options, hasLength(4));
    await tester.tap(
      find.byKey(ValueKey('sign-choice-${exercise.targetLetter}')),
    );
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<InkWell>(
            find.descendant(
              of: find.byKey(ValueKey('sign-choice-${exercise.targetLetter}')),
              matching: find.byType(InkWell),
            ),
          )
          .onTap,
      isNull,
    );
  }

  Future<void> completeMatchingExercise(WidgetTester tester) async {
    var exercise = tester.widget<MultiLetterMatchingExercise>(
      find.byType(MultiLetterMatchingExercise),
    );
    final wrongLetter = exercise.letterOptions.firstWhere(
      (letter) => letter != exercise.signLetters.first,
    );
    await tester.tap(find.byKey(ValueKey('matching-letter-$wrongLetter')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('matching-sign-0')));
    await tester.pump();
    expect(find.text('Not a match. Try another pair.'), findsOneWidget);
    exercise = tester.widget<MultiLetterMatchingExercise>(
      find.byType(MultiLetterMatchingExercise),
    );
    expect(exercise.selectedAnswers.first, isNull);
    expect(exercise.incorrectSignIndex, 0);
    await tester.pump(const Duration(milliseconds: 800));

    for (var index = 0; index < exercise.signLetters.length; index++) {
      await tester.tap(find.byKey(ValueKey('matching-sign-$index')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(ValueKey('matching-letter-${exercise.signLetters[index]}')),
      );
      await tester.pumpAndSettle();
    }
  }

  /// Answers whatever question is on screen correctly and returns its type.
  Future<Type> answerQuestion(WidgetTester tester, {required bool last}) async {
    final barrelBefore = tester
        .widget<BarrelProgress>(find.byType(BarrelProgress))
        .value;
    final hasCamera = find
        .byType(SignRecognitionExercise)
        .evaluate()
        .isNotEmpty;
    // Gragas stands beside the camera, and only in camera exercises.
    expect(
      find.byKey(const ValueKey('practice-gragas')),
      hasCamera ? findsOneWidget : findsNothing,
    );
    late final Type type;
    if (find.byType(WordSpellingExercise).evaluate().isNotEmpty) {
      type = WordSpellingExercise;
      await completeCameraExercise(tester);
    } else if (find.byType(SignSigningExercise).evaluate().isNotEmpty) {
      type = SignSigningExercise;
      await completeCameraExercise(tester);
    } else if (find.byType(SignChoiceExercise).evaluate().isNotEmpty) {
      type = SignChoiceExercise;
      await completeChoiceExercise(tester);
    } else {
      type = MultiLetterMatchingExercise;
      await completeMatchingExercise(tester);
    }
    expect(find.text('Correct!'), findsOneWidget);
    // Signed out: no XP toast, so the barrel fills as soon as it's answered.
    expect(
      tester.widget<BarrelProgress>(find.byType(BarrelProgress)).value,
      closeTo(barrelBefore + 0.1, 1e-9),
    );
    if (hasCamera) {
      expect(find.textContaining('Gragas drinkBarrel'), findsOneWidget);
    }
    await tester.tap(find.text(last ? 'Finish practice' : 'Continue'));
    await tester.pumpAndSettle();
    return type;
  }

  testWidgets('new letters only get recognition and guided signing', (
    WidgetTester tester,
  ) async {
    final soundSettings = await pumpPractice(
      tester,
      letters: [_mastery('A', 0), _mastery('B', 0)],
      words: [_word('CAT')],
    );

    for (var question = 1; question <= 10; question++) {
      expect(find.text('QUESTION $question OF 10'), findsOneWidget);
      // Each letter needs 2 correct answers (of 6) to leave the beginner
      // stage, and the same letter never comes twice in a row, so the first
      // three questions are beginner exercises.
      final beginner = question <= 3;
      if (beginner && find.byType(SignSigningExercise).evaluate().isNotEmpty) {
        expect(
          tester
              .widget<SignSigningExercise>(find.byType(SignSigningExercise))
              .type,
          SignSigningType.image,
        );
        final letter = tester
            .widget<SignSigningExercise>(find.byType(SignSigningExercise))
            .letter;
        expect(
          tester
              .widget<Text>(
                find.byKey(const ValueKey('sign-signing-image-letter')),
              )
              .data,
          letter,
        );
      }
      final type = await answerQuestion(tester, last: question == 10);
      if (beginner) {
        expect(type, isNot(MultiLetterMatchingExercise));
        expect(type, isNot(WordSpellingExercise));
      }
    }

    expect(find.text('Practice complete!'), findsOneWidget);
    expect(find.text('You got 10 out of 10 right.'), findsOneWidget);

    // Both block letters were practiced; every answer was right, so each
    // letter's mastery went up by its number of attempts.
    expect(find.text('Letters practiced'), findsOneWidget);
    for (final character in ['A', 'B']) {
      final row = find.byKey(ValueKey('letter-progress-$character'));
      expect(row, findsOneWidget);
      final summary = tester
          .widgetList<Text>(
            find.descendant(of: row, matching: find.byType(Text)),
          )
          .map((text) => text.data)
          .toList();
      final attempts = int.parse(
        RegExp(r'^(\d+) / (\d+) correct$')
            .firstMatch(summary.firstWhere((t) => t!.endsWith('correct'))!)!
            .group(2)!,
      );
      final gain = attempts > _threshold ? _threshold : attempts;
      expect(summary, contains('Mastery $gain / $_threshold'));
      expect(summary, contains('+$gain'));
    }
    expect(
      soundSettings.effects.where((effect) => effect == SoundEffect.success),
      hasLength(10),
    );
    debugDefaultTargetPlatformOverride = null;
  });

  testWidgets('well-known letters get matching, memory signing and spelling', (
    WidgetTester tester,
  ) async {
    final seen = <Type>{};
    for (var seed = 0; seed < 4; seed++) {
      await pumpPractice(
        tester,
        letters: [
          _mastery('C', _threshold - 1),
          _mastery('A', _threshold - 1),
          _mastery('T', _threshold - 1),
        ],
        words: [_word('CAT')],
        seed: seed,
      );
      for (var question = 1; question <= 10; question++) {
        if (find.byType(SignSigningExercise).evaluate().isNotEmpty) {
          expect(
            tester
                .widget<SignSigningExercise>(find.byType(SignSigningExercise))
                .type,
            SignSigningType.letter,
          );
        }
        final type = await answerQuestion(tester, last: question == 10);
        expect(type, isNot(SignChoiceExercise));
        seen.add(type);
      }
      expect(find.text('Practice complete!'), findsOneWidget);
    }
    expect(
      seen,
      containsAll([
        SignSigningExercise,
        MultiLetterMatchingExercise,
        WordSpellingExercise,
      ]),
    );
    debugDefaultTargetPlatformOverride = null;
  });
}

const _threshold = 6;

LetterMastery _mastery(String character, int score) => LetterMastery(
  letter: _letter(character),
  progress: LetterProgress(
    masteryScore: score,
    totalAttempts: score,
    correctAttempts: score,
    incorrectAttempts: 0,
  ),
  masteryGap: _threshold - score,
);

LearningLetter _letter(String character) => LearningLetter(
  id: character,
  character: character,
  order: character.codeUnitAt(0) - 64,
  language: 'ASL',
  imagePath: 'assets/asl-signs/$character.png',
  videoPath: null,
  isActive: true,
);

LearningWord _word(String text) => LearningWord(
  id: text.toLowerCase(),
  text: text,
  normalizedText: text,
  letterIds: text.split(''),
  language: 'ASL',
  difficulty: 1,
  isActive: true,
);
