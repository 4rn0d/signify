import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/quests_page.dart';
import 'package:frontend/services/audio_settings_service.dart';
import 'package:frontend/services/quest_service.dart';

class _FakeQuestRepository implements QuestRepository {
  _FakeQuestRepository(this.board);

  QuestBoard board;
  final List<String> claimCalls = [];
  int loadCalls = 0;

  @override
  Future<QuestBoard> loadQuests(String uid) async {
    loadCalls++;
    return board;
  }

  @override
  Future<bool> claimQuest(String uid, String claimId) async {
    claimCalls.add(claimId);
    final dailyQuests = [
      for (final quest in board.dailyQuests)
        if (quest.claimId == claimId) _copy(quest, isClaimed: true) else quest,
    ];
    var bonus = board.dailyBonus;
    final achievements = [
      for (final quest in board.achievements)
        if (quest.claimId == claimId) _copy(quest, isClaimed: true) else quest,
    ];
    if (bonus.claimId == claimId) {
      bonus = _copy(bonus, isClaimed: true);
    }
    final claimedDailyCount = dailyQuests
        .where((quest) => quest.isClaimed)
        .length;
    bonus = _copy(
      bonus,
      progress: claimedDailyCount,
      isComplete: claimedDailyCount == 3,
    );
    board = QuestBoard(
      dailyQuests: dailyQuests,
      dailyBonus: bonus,
      achievements: achievements,
    );
    return true;
  }

  QuestItem _copy(
    QuestItem quest, {
    int? progress,
    bool? isComplete,
    bool? isClaimed,
  }) {
    return QuestItem(
      id: quest.id,
      claimId: quest.claimId,
      title: quest.title,
      description: quest.description,
      progress: progress ?? quest.progress,
      goal: quest.goal,
      rewardXp: quest.rewardXp,
      isComplete: isComplete ?? quest.isComplete,
      isClaimed: isClaimed ?? quest.isClaimed,
      progressDetail: quest.progressDetail,
    );
  }
}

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

QuestItem _quest({
  required String id,
  required String claimId,
  required String title,
  required int progress,
  required int goal,
  required int rewardXp,
  bool? isComplete,
  bool isClaimed = false,
}) {
  return QuestItem(
    id: id,
    claimId: claimId,
    title: title,
    description: 'Test quest description.',
    progress: progress,
    goal: goal,
    rewardXp: rewardXp,
    isComplete: isComplete ?? progress >= goal,
    isClaimed: isClaimed,
  );
}

QuestBoard _board({bool allDailyClaimed = false}) {
  final dailyQuests = [
    for (var index = 1; index <= 3; index++)
      _quest(
        id: 'daily_$index',
        claimId: 'daily_claim_$index',
        title: 'Daily challenge $index',
        progress: 3,
        goal: 3,
        rewardXp: 20 + index,
        isClaimed: allDailyClaimed,
      ),
  ];
  return QuestBoard(
    dailyQuests: dailyQuests,
    dailyBonus: _quest(
      id: 'daily_bonus',
      claimId: 'daily_bonus_claim',
      title: 'Daily trio bonus',
      progress: allDailyClaimed ? 3 : 0,
      goal: 3,
      rewardXp: QuestService.dailyBonusXp,
      isComplete: allDailyClaimed,
    ),
    achievements: [
      _quest(
        id: 'reach_level_3',
        claimId: 'reach_level_3',
        title: 'Level 3',
        progress: 3,
        goal: 3,
        rewardXp: 15,
      ),
    ],
  );
}

void main() {
  testWidgets('reloads quests when the app resumes', (
    WidgetTester tester,
  ) async {
    final quests = _FakeQuestRepository(_board());
    await tester.pumpWidget(
      MaterialApp(
        home: QuestsPage(
          userId: 'player-1',
          questService: quests,
          soundSettings: _FakeSoundSettingsController(),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(quests.loadCalls, 1);

    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    await tester.pumpAndSettle();

    expect(quests.loadCalls, 2);
  });

  testWidgets('shows daily quests, trio bonus, and permanent achievements', (
    WidgetTester tester,
  ) async {
    final quests = _FakeQuestRepository(_board());
    await tester.pumpWidget(
      MaterialApp(
        home: QuestsPage(
          userId: 'player-1',
          questService: quests,
          soundSettings: _FakeSoundSettingsController(),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Daily quests'), findsOneWidget);
    expect(find.text('Daily challenge 1'), findsOneWidget);
    expect(find.text('Daily trio bonus'), findsOneWidget);
    expect(find.text('Permanent achievements'), findsOneWidget);
    expect(find.text('Level 3'), findsOneWidget);
    final bonusClaim = find.descendant(
      of: find.ancestor(
        of: find.text('Daily trio bonus'),
        matching: find.byType(Card),
      ),
      matching: find.text('Claim 15 XP'),
    );
    final bonusButton = tester.widget<FilledButton>(
      find.ancestor(of: bonusClaim, matching: find.byType(FilledButton)),
    );
    expect(bonusButton.onPressed, isNull);
  });

  testWidgets('claims a completed achievement and plays achievement sound', (
    WidgetTester tester,
  ) async {
    final quests = _FakeQuestRepository(_board());
    final soundSettings = _FakeSoundSettingsController();
    await tester.pumpWidget(
      MaterialApp(
        home: QuestsPage(
          userId: 'player-1',
          questService: quests,
          soundSettings: soundSettings,
        ),
      ),
    );
    await tester.pumpAndSettle();

    final achievementClaim = find.descendant(
      of: find.ancestor(of: find.text('Level 3'), matching: find.byType(Card)),
      matching: find.text('Claim 15 XP'),
    );
    await tester.ensureVisible(achievementClaim);
    await tester.tap(achievementClaim);
    await tester.pumpAndSettle();

    expect(quests.claimCalls, ['reach_level_3']);
    expect(soundSettings.effects, [SoundEffect.uiPop, SoundEffect.achievement]);
    expect(find.text('Claimed'), findsOneWidget);
  });

  testWidgets('daily bonus unlocks only after all three daily claims', (
    WidgetTester tester,
  ) async {
    final quests = _FakeQuestRepository(_board(allDailyClaimed: true));
    final soundSettings = _FakeSoundSettingsController();
    await tester.pumpWidget(
      MaterialApp(
        home: QuestsPage(
          userId: 'player-1',
          questService: quests,
          soundSettings: soundSettings,
        ),
      ),
    );
    await tester.pumpAndSettle();

    final bonusClaim = find.descendant(
      of: find.ancestor(
        of: find.text('Daily trio bonus'),
        matching: find.byType(Card),
      ),
      matching: find.text('Claim 15 XP'),
    );
    await tester.ensureVisible(bonusClaim);
    await tester.tap(bonusClaim);
    await tester.pumpAndSettle();

    expect(quests.claimCalls, ['daily_bonus_claim']);
    expect(quests.board.dailyBonus.isClaimed, isTrue);
    expect(find.text('Claimed'), findsNWidgets(4));
  });
}
