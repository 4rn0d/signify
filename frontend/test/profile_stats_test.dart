import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/models/learning_models.dart';
import 'package:frontend/services/profile_stats_service.dart';

ActivityRecord _at(DateTime time, {bool correct = true, int xp = 10}) =>
    ActivityRecord(createdAt: time, isCorrect: correct, xpEarned: xp);

LetterProgress _progress(int score, {int wordsSpelled = 2}) =>
    LetterProgress(
      masteryScore: score,
      totalAttempts: score,
      correctAttempts: score,
      incorrectAttempts: 0,
      wordsSpelled: wordsSpelled,
    );

void main() {
  // Wednesday 2026-11-25 at noon.
  final now = DateTime(2026, 11, 25, 12);

  test('each level costs more XP than the last', () {
    expect(ProfileStatsService.xpToAdvance(1), 250);
    expect(ProfileStatsService.xpToAdvance(2), 350);
    expect(ProfileStatsService.xpToAdvance(9), 1050);
    expect(ProfileStatsService.totalXpForLevel(1), 0);
    expect(ProfileStatsService.totalXpForLevel(2), 250);
    expect(ProfileStatsService.totalXpForLevel(3), 600);
    expect(ProfileStatsService.totalXpForLevel(5), 1600);
    expect(ProfileStatsService.totalXpForLevel(10), 5850);
  });

  test('levelForExp places XP on the scaling curve', () {
    final service = ProfileStatsService();

    final start = service.levelForExp(0);
    expect(start.level, 1);
    expect(start.xpIntoLevel, 0);
    expect(start.xpForLevel, 250);

    // One full practice session is not a level any more.
    final oneSession = service.levelForExp(100);
    expect(oneSession.level, 1);
    expect(oneSession.xpToNext, 150);

    final justUp = service.levelForExp(250);
    expect(justUp.level, 2);
    expect(justUp.xpIntoLevel, 0);
    expect(justUp.xpForLevel, 350);

    final mid = service.levelForExp(1000);
    expect(mid.level, 3);
    expect(mid.xpIntoLevel, 400);
    expect(mid.xpForLevel, 450);
    expect(mid.title, 'Beginner');

    expect(service.levelForExp(1600).title, 'Signer');
    expect(service.levelForExp(5850).level, 10);
    expect(service.levelForExp(5849).level, 9);
    expect(service.levelForExp(-20).level, 1);
  });

  test('empty activity gives zeroed stats', () {
    final stats = ProfileStats.compute(
      activity: const [],
      progress: const [],
      masteryThreshold: 5,
      now: now,
    );
    expect(stats.currentStreak, 0);
    expect(stats.longestStreak, 0);
    expect(stats.exercisesCompleted, 0);
    expect(stats.quizAccuracy, isNull);
    expect(stats.weeklyXp, 0);
    expect(stats.activeDays, isEmpty);
  });

  test('computes streaks, accuracy, weekly XP and mastered signs', () {
    final stats = ProfileStats.compute(
      activity: [
        // Old 4-day run in October.
        for (var d = 1; d <= 4; d++) _at(DateTime(2026, 10, d)),
        // Current run: Nov 23 (Mon) - Nov 24 (Tue), today not yet practiced.
        _at(DateTime(2026, 11, 22, 9), xp: 10), // Sunday, last week
        _at(DateTime(2026, 11, 23, 9), correct: false, xp: 0),
        _at(DateTime(2026, 11, 24, 9)),
        _at(DateTime(2026, 11, 24, 18)),
      ],
      progress: [
        _progress(5),
        _progress(5),
        _progress(5, wordsSpelled: 1), // spelling test not passed yet
        _progress(2),
      ],
      masteryThreshold: 5,
      now: now,
    );

    expect(stats.currentStreak, 3); // 22, 23, 24 - alive until end of today
    expect(stats.longestStreak, 4);
    expect(stats.exercisesCompleted, 8);
    expect(stats.quizAccuracy, closeTo(7 / 8, 1e-9));
    expect(stats.weeklyXp, 20); // Nov 23 onward
    expect(stats.signsLearned, 2);
    expect(stats.activeDays, {22, 23, 24});
  });

  test('streak breaks after a missed day', () {
    final stats = ProfileStats.compute(
      activity: [_at(DateTime(2026, 11, 23))],
      progress: const [],
      masteryThreshold: 5,
      now: now,
    );
    expect(stats.currentStreak, 0);
    expect(stats.longestStreak, 1);
  });
}
