import 'package:cloud_firestore/cloud_firestore.dart';

class QuestProgress {
  const QuestProgress({
    required this.completedTasks,
    required this.rewardClaimed,
  });

  static const taskGoal = 10;

  final int completedTasks;
  final bool rewardClaimed;

  bool get isComplete => completedTasks >= taskGoal;
  int get displayedTasks => completedTasks.clamp(0, taskGoal);
  double get fraction => (completedTasks / taskGoal).clamp(0, 1).toDouble();
}

abstract interface class QuestRepository {
  Future<QuestProgress> loadProgress(String uid);
  Future<bool> claimTenTaskReward(String uid);
}

class QuestService implements QuestRepository {
  QuestService({FirebaseFirestore? firestore})
    : _firestore = firestore ?? FirebaseFirestore.instance;

  static const rewardXp = 100;
  static const _questId = 'complete_10_tasks';

  final FirebaseFirestore _firestore;

  DocumentReference<Map<String, dynamic>> _userDocument(String uid) {
    if (uid.trim().isEmpty) {
      throw ArgumentError.value(uid, 'uid', 'A signed-in user is required.');
    }
    return _firestore.collection('users').doc(uid);
  }

  @override
  Future<QuestProgress> loadProgress(String uid) async {
    final user = _userDocument(uid);
    final attempts = await user.collection('attempts').get();
    final quest = await user.collection('quests').doc(_questId).get();
    return QuestProgress(
      completedTasks: attempts.docs.length,
      rewardClaimed: quest.exists,
    );
  }

  @override
  Future<bool> claimTenTaskReward(String uid) async {
    final user = _userDocument(uid);
    final attempts = await user.collection('attempts').get();
    final completedTasks = attempts.docs.length;
    if (completedTasks < QuestProgress.taskGoal) return false;

    final quest = user.collection('quests').doc(_questId);
    return _firestore.runTransaction((transaction) async {
      final questSnapshot = await transaction.get(quest);
      if (questSnapshot.exists) return false;

      final userSnapshot = await transaction.get(user);
      if (!userSnapshot.exists) {
        throw StateError('User profile does not exist for quest reward.');
      }

      transaction.set(quest, {
        'completedTasks': completedTasks,
        'rewardXp': rewardXp,
        'claimedAt': FieldValue.serverTimestamp(),
      });
      transaction.update(user, {
        'exp': FieldValue.increment(rewardXp),
        'updatedAt': FieldValue.serverTimestamp(),
      });
      return true;
    });
  }
}
