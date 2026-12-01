import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/quests_page.dart';
import 'package:frontend/services/audio_settings_service.dart';
import 'package:frontend/services/quest_service.dart';

class _FakeQuestRepository implements QuestRepository {
  _FakeQuestRepository(this.progress);

  QuestProgress progress;
  int claimCalls = 0;

  @override
  Future<QuestProgress> loadProgress(String uid) async => progress;

  @override
  Future<bool> claimTenTaskReward(String uid) async {
    claimCalls++;
    if (!progress.isComplete || progress.rewardClaimed) return false;
    progress = QuestProgress(
      completedTasks: progress.completedTasks,
      rewardClaimed: true,
    );
    return true;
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

void main() {
  testWidgets('claiming the 10-task quest awards and plays achievement', (
    WidgetTester tester,
  ) async {
    final quests = _FakeQuestRepository(
      const QuestProgress(completedTasks: 10, rewardClaimed: false),
    );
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

    expect(find.text('10 / 10 tasks'), findsOneWidget);
    expect(find.text('Complete 10 practice tasks'), findsOneWidget);
    await tester.tap(find.text('Claim 100 XP'));
    await tester.pumpAndSettle();

    expect(quests.claimCalls, 1);
    expect(soundSettings.effects, [SoundEffect.uiPop, SoundEffect.achievement]);
    expect(find.text('Reward claimed'), findsOneWidget);
  });
}
