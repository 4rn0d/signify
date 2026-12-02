import 'dart:math' as math;

import 'package:cloud_firestore/cloud_firestore.dart';

import '../models/learning_models.dart';
import 'profile_stats_service.dart';

class QuestItem {
  const QuestItem({
    required this.id,
    required this.claimId,
    required this.title,
    required this.description,
    required this.progress,
    required this.goal,
    required this.rewardXp,
    required this.isComplete,
    required this.isClaimed,
    this.progressDetail,
  });

  final String id;
  final String claimId;
  final String title;
  final String description;
  final int progress;
  final int goal;
  final int rewardXp;
  final bool isComplete;
  final bool isClaimed;
  final String? progressDetail;

  bool get canClaim => isComplete && !isClaimed;
  double get fraction => (progress / goal).clamp(0, 1).toDouble();
}

class QuestBoard {
  const QuestBoard({
    required this.dailyQuests,
    required this.dailyBonus,
    required this.achievements,
  });

  final List<QuestItem> dailyQuests;
  final QuestItem dailyBonus;
  final List<QuestItem> achievements;
}

abstract interface class QuestRepository {
  Future<QuestBoard> loadQuests(String uid);
  Future<bool> claimQuest(String uid, String claimId);
}

enum _QuestMetric {
  dailyTasks,
  dailyCorrect,
  dailySigns,
  dailyXp,
  dailyExerciseTypes,
  totalTasks,
  level,
  signsLearned,
  longestStreak,
  accuracy,
}

class _QuestTemplate {
  const _QuestTemplate({
    required this.id,
    required this.title,
    required this.description,
    required this.goal,
    required this.rewardXp,
    required this.metric,
  });

  final String id;
  final String title;
  final String description;
  final int goal;
  final int rewardXp;
  final _QuestMetric metric;
}

class QuestService implements QuestRepository {
  QuestService({FirebaseFirestore? firestore})
    : _firestore = firestore ?? FirebaseFirestore.instance;

  static const dailyBonusXp = 15;
  static final _epoch = DateTime.utc(1970, 1, 1);
  static const _dailyTemplates = <_QuestTemplate>[
    _QuestTemplate(
      id: 'tasks_3',
      title: 'Warm-up',
      description: 'Complete 3 practice tasks today.',
      goal: 3,
      rewardXp: 5,
      metric: _QuestMetric.dailyTasks,
    ),
    _QuestTemplate(
      id: 'tasks_5',
      title: 'Practice session',
      description: 'Complete 5 practice tasks today.',
      goal: 5,
      rewardXp: 7,
      metric: _QuestMetric.dailyTasks,
    ),
    _QuestTemplate(
      id: 'tasks_10',
      title: 'Focused session',
      description: 'Complete 10 practice tasks today.',
      goal: 10,
      rewardXp: 10,
      metric: _QuestMetric.dailyTasks,
    ),
    _QuestTemplate(
      id: 'correct_3',
      title: 'Getting it right',
      description: 'Get 3 correct answers today.',
      goal: 3,
      rewardXp: 5,
      metric: _QuestMetric.dailyCorrect,
    ),
    _QuestTemplate(
      id: 'correct_5',
      title: 'Sharp signs',
      description: 'Get 5 correct answers today.',
      goal: 5,
      rewardXp: 8,
      metric: _QuestMetric.dailyCorrect,
    ),
    _QuestTemplate(
      id: 'signs_2',
      title: 'A little variety',
      description: 'Practice 2 different signs today.',
      goal: 2,
      rewardXp: 5,
      metric: _QuestMetric.dailySigns,
    ),
    _QuestTemplate(
      id: 'signs_4',
      title: 'Broaden your vocabelly',
      description: 'Practice 4 different signs today.',
      goal: 4,
      rewardXp: 8,
      metric: _QuestMetric.dailySigns,
    ),
    _QuestTemplate(
      id: 'xp_20',
      title: 'Earn your XP',
      description: 'Earn 20 XP from practice today.',
      goal: 20,
      rewardXp: 5,
      metric: _QuestMetric.dailyXp,
    ),
    _QuestTemplate(
      id: 'xp_40',
      title: 'XP boost',
      description: 'Earn 40 XP from practice today.',
      goal: 40,
      rewardXp: 8,
      metric: _QuestMetric.dailyXp,
    ),
    _QuestTemplate(
      id: 'types_2',
      title: 'Mix it up',
      description: 'Try 2 different exercise types today.',
      goal: 2,
      rewardXp: 7,
      metric: _QuestMetric.dailyExerciseTypes,
    ),
  ];
  static const _dailyQuestGroups = <List<String>>[
    ['tasks_3', 'tasks_5', 'tasks_10'],
    ['correct_3', 'correct_5'],
    ['signs_2', 'signs_4', 'types_2', 'xp_20', 'xp_40'],
  ];

  static const _achievementTemplates = <_QuestTemplate>[
    _QuestTemplate(
      id: 'reach_level_3',
      title: 'Level 3',
      description: 'Reach level 3.',
      goal: 3,
      rewardXp: 15,
      metric: _QuestMetric.level,
    ),
    _QuestTemplate(
      id: 'reach_level_5',
      title: 'Level 5',
      description: 'Reach level 5.',
      goal: 5,
      rewardXp: 25,
      metric: _QuestMetric.level,
    ),
    _QuestTemplate(
      id: 'reach_level_10',
      title: 'Level 10',
      description: 'Reach level 10.',
      goal: 10,
      rewardXp: 40,
      metric: _QuestMetric.level,
    ),
    _QuestTemplate(
      id: 'learn_20_signs',
      title: 'Confident signer',
      description: 'Learn 20 signs.',
      goal: 20,
      rewardXp: 20,
      metric: _QuestMetric.signsLearned,
    ),
    _QuestTemplate(
      id: 'learn_26_signs',
      title: 'Alphabet master',
      description: 'Learn all 26 letters.',
      goal: 26,
      rewardXp: 35,
      metric: _QuestMetric.signsLearned,
    ),
    _QuestTemplate(
      id: 'streak_7_days',
      title: 'One week strong',
      description: 'Practice on 7 consecutive days.',
      goal: 7,
      rewardXp: 25,
      metric: _QuestMetric.longestStreak,
    ),
    _QuestTemplate(
      id: 'streak_30_days',
      title: 'A month of practice',
      description: 'Practice on 30 consecutive days.',
      goal: 30,
      rewardXp: 50,
      metric: _QuestMetric.longestStreak,
    ),
    _QuestTemplate(
      id: 'tasks_100',
      title: 'Practice champion',
      description: 'Complete 100 practice tasks.',
      goal: 100,
      rewardXp: 20,
      metric: _QuestMetric.totalTasks,
    ),
    _QuestTemplate(
      id: 'tasks_500',
      title: 'Practice legend',
      description: 'Complete 500 practice tasks.',
      goal: 500,
      rewardXp: 45,
      metric: _QuestMetric.totalTasks,
    ),
    _QuestTemplate(
      id: 'accuracy_95_100',
      title: 'Precision signer',
      description: 'Reach 95% accuracy over at least 100 attempts.',
      goal: 100,
      rewardXp: 30,
      metric: _QuestMetric.accuracy,
    ),
  ];

  final FirebaseFirestore _firestore;

  static List<String> dailyQuestIdsForDate(DateTime date) {
    final day = DateTime.utc(date.year, date.month, date.day);
    final dayIndex = day.difference(_epoch).inDays;
    return [
      for (final group in _dailyQuestGroups) group[dayIndex % group.length],
    ];
  }

  DocumentReference<Map<String, dynamic>> _userDocument(String uid) {
    if (uid.trim().isEmpty) {
      throw ArgumentError.value(uid, 'uid', 'A signed-in user is required.');
    }
    return _firestore.collection('users').doc(uid);
  }

  @override
  Future<QuestBoard> loadQuests(String uid) async {
    final now = DateTime.now();
    final dateKey = _dateKey(now);
    final user = _userDocument(uid);
    final attemptsFuture = user.collection('attempts').get();
    final profileFuture = user.get();
    final progressFuture = user.collection('letterProgress').get();
    final configFuture = _firestore
        .collection('learningConfig')
        .doc('default')
        .get();
    final dailyTemplates = _dailyTemplatesForDate(now);
    final dailyClaimIds = [
      for (final template in dailyTemplates)
        _dailyClaimId(dateKey, template.id),
    ];
    final bonusClaimId = _dailyBonusClaimId(dateKey);
    final claimIds = [
      ...dailyClaimIds,
      bonusClaimId,
      for (final template in _achievementTemplates) template.id,
    ];
    final claimsFuture = Future.wait(
      claimIds.map((id) => user.collection('quests').doc(id).get()),
    );

    final results = await Future.wait([
      attemptsFuture,
      profileFuture,
      progressFuture,
      configFuture,
      claimsFuture,
    ]);
    final attempts = results[0] as QuerySnapshot<Map<String, dynamic>>;
    final profile = results[1] as DocumentSnapshot<Map<String, dynamic>>;
    final progress = results[2] as QuerySnapshot<Map<String, dynamic>>;
    final configSnapshot = results[3] as DocumentSnapshot<Map<String, dynamic>>;
    final claimSnapshots =
        results[4] as List<DocumentSnapshot<Map<String, dynamic>>>;

    final profileData = profile.data();
    final configData = configSnapshot.data();
    if (profileData == null) {
      throw StateError('User profile does not exist for quests.');
    }
    if (configData == null) {
      throw StateError('Firestore document learningConfig/default is missing.');
    }
    final exp = profileData['exp'];
    if (exp is! num) {
      throw const FormatException('User profile has invalid XP.');
    }

    final config = LearningConfig.fromMap(configData);
    final letters = progress.docs
        .map((doc) => LetterProgress.fromMap(doc.data()))
        .toList(growable: false);
    final records = attempts.docs
        .map((doc) => ActivityRecord.fromMap(doc.data()))
        .whereType<ActivityRecord>()
        .toList(growable: false);
    final stats = ProfileStats.compute(
      activity: records,
      progress: letters,
      masteryThreshold: config.masteryThreshold,
      now: now,
    );
    final masteredSigns = letters
        .where((letter) => letter.masteryScore >= config.masteryThreshold)
        .length;
    final level = ProfileStatsService.levelFor(math.max(0, exp.toInt()));
    final claimedIds = {
      for (final claim in claimSnapshots)
        if (claim.exists) claim.id,
    };

    final todayAttempts = attempts.docs
        .where((doc) => _isSameLocalDay(doc.data()['createdAt'], now))
        .toList(growable: false);
    final dailyMetrics = _dailyMetrics(todayAttempts);
    final dailyQuests = [
      for (final template in dailyTemplates)
        _itemFor(
          template,
          _dailyClaimId(dateKey, template.id),
          dailyMetrics,
          claimedIds,
          totalTasks: attempts.docs.length,
          level: level,
          signsLearned: masteredSigns,
          longestStreak: stats.longestStreak,
          accuracy: stats.quizAccuracy,
          accuracyAttempts: records.length,
        ),
    ];
    final claimedDailyCount = dailyQuests
        .where((quest) => quest.isClaimed)
        .length;
    final bonus = QuestItem(
      id: 'daily_bonus',
      claimId: bonusClaimId,
      title: 'Daily trio bonus',
      description: 'Claim all 3 daily quests to earn a bonus.',
      progress: claimedDailyCount,
      goal: 3,
      rewardXp: dailyBonusXp,
      isComplete: claimedDailyCount == 3,
      isClaimed: claimedIds.contains(bonusClaimId),
    );
    final achievements = [
      for (final template in _achievementTemplates)
        _itemFor(
          template,
          template.id,
          const {},
          claimedIds,
          totalTasks: attempts.docs.length,
          level: level,
          signsLearned: masteredSigns,
          longestStreak: stats.longestStreak,
          accuracy: stats.quizAccuracy,
          accuracyAttempts: records.length,
        ),
    ];

    return QuestBoard(
      dailyQuests: dailyQuests,
      dailyBonus: bonus,
      achievements: achievements,
    );
  }

  @override
  Future<bool> claimQuest(String uid, String claimId) async {
    final board = await loadQuests(uid);
    final quests = [
      ...board.dailyQuests,
      board.dailyBonus,
      ...board.achievements,
    ];
    QuestItem? quest;
    for (final item in quests) {
      if (item.claimId == claimId) {
        quest = item;
        break;
      }
    }
    final selectedQuest = quest;
    if (selectedQuest == null) {
      throw ArgumentError.value(claimId, 'claimId', 'Unknown quest claim.');
    }
    if (!selectedQuest.canClaim) return false;

    final user = _userDocument(uid);
    final claim = user.collection('quests').doc(claimId);
    return _firestore.runTransaction((transaction) async {
      final claimSnapshot = await transaction.get(claim);
      if (claimSnapshot.exists) return false;

      final userSnapshot = await transaction.get(user);
      if (!userSnapshot.exists) {
        throw StateError('User profile does not exist for quest reward.');
      }

      transaction.set(claim, {
        'rewardXp': selectedQuest.rewardXp,
        'claimedAt': FieldValue.serverTimestamp(),
      });
      transaction.update(user, {
        'exp': FieldValue.increment(selectedQuest.rewardXp),
        'updatedAt': FieldValue.serverTimestamp(),
        'lastQuestClaimId': claimId,
      });
      return true;
    });
  }

  List<_QuestTemplate> _dailyTemplatesForDate(DateTime date) {
    final byId = {
      for (final template in _dailyTemplates) template.id: template,
    };
    return dailyQuestIdsForDate(date)
        .map((id) => byId[id]!)
        .toList(growable: false);
  }

  QuestItem _itemFor(
    _QuestTemplate template,
    String claimId,
    Map<String, int> dailyMetrics,
    Set<String> claimedIds, {
    required int totalTasks,
    required int level,
    required int signsLearned,
    required int longestStreak,
    required double? accuracy,
    required int accuracyAttempts,
  }) {
    final int progress;
    final bool isComplete;
    String? progressDetail;
    switch (template.metric) {
      case _QuestMetric.dailyTasks:
      case _QuestMetric.dailyCorrect:
      case _QuestMetric.dailySigns:
      case _QuestMetric.dailyXp:
      case _QuestMetric.dailyExerciseTypes:
        final value = dailyMetrics[template.id] ?? 0;
        progress = value.clamp(0, template.goal).toInt();
        isComplete = value >= template.goal;
      case _QuestMetric.totalTasks:
        progress = totalTasks.clamp(0, template.goal).toInt();
        isComplete = totalTasks >= template.goal;
      case _QuestMetric.level:
        progress = level.clamp(0, template.goal).toInt();
        isComplete = level >= template.goal;
      case _QuestMetric.signsLearned:
        progress = signsLearned.clamp(0, template.goal).toInt();
        isComplete = signsLearned >= template.goal;
      case _QuestMetric.longestStreak:
        progress = longestStreak.clamp(0, template.goal).toInt();
        isComplete = longestStreak >= template.goal;
      case _QuestMetric.accuracy:
        progress = accuracyAttempts.clamp(0, template.goal).toInt();
        isComplete =
            accuracyAttempts >= template.goal && (accuracy ?? 0) >= 0.95;
        progressDetail = '${((accuracy ?? 0) * 100).round()}% current accuracy';
    }

    return QuestItem(
      id: template.id,
      claimId: claimId,
      title: template.title,
      description: template.description,
      progress: progress,
      goal: template.goal,
      rewardXp: template.rewardXp,
      isComplete: isComplete,
      isClaimed: claimedIds.contains(claimId),
      progressDetail: progressDetail,
    );
  }

  Map<String, int> _dailyMetrics(
    List<QueryDocumentSnapshot<Map<String, dynamic>>> attempts,
  ) {
    var correct = 0;
    var xp = 0;
    final signs = <String>{};
    final exerciseTypes = <String>{};
    for (final attempt in attempts) {
      final data = attempt.data();
      if (ActivityRecord.fromMap(data)?.isCorrect == true) correct++;
      final earnedXp = data['xpEarned'];
      if (earnedXp is num) xp += earnedXp.toInt();
      final exerciseType = data['exerciseType'];
      if (exerciseType is String) exerciseTypes.add(exerciseType);
      final letterIds = data['letterIds'];
      if (letterIds is List) {
        signs.addAll(letterIds.whereType<String>());
      }
      final results = data['letterResults'];
      if (results is List) {
        for (final result in results.whereType<Map>()) {
          final letterId = result['letterId'];
          if (letterId is String) signs.add(letterId);
        }
      }
    }

    return {
      'tasks_3': attempts.length,
      'tasks_5': attempts.length,
      'tasks_10': attempts.length,
      'correct_3': correct,
      'correct_5': correct,
      'signs_2': signs.length,
      'signs_4': signs.length,
      'xp_20': xp,
      'xp_40': xp,
      'types_2': exerciseTypes.length,
    };
  }

  bool _isSameLocalDay(Object? value, DateTime now) {
    if (value is! Timestamp) return false;
    final time = value.toDate().toLocal();
    return time.year == now.year &&
        time.month == now.month &&
        time.day == now.day;
  }

  String _dateKey(DateTime date) {
    final year = date.year.toString().padLeft(4, '0');
    final month = date.month.toString().padLeft(2, '0');
    final day = date.day.toString().padLeft(2, '0');
    return '$year$month$day';
  }

  String _dailyClaimId(String dateKey, String questId) =>
      'daily_${dateKey}_$questId';

  String _dailyBonusClaimId(String dateKey) =>
      'daily_${dateKey}_all_three_bonus';
}
