import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/endless_practice_page.dart';
import 'package:frontend/services/audio_settings_service.dart';

class _FakeSoundSettingsController extends ChangeNotifier
    implements SoundSettingsController {
  final List<SoundEffect> effects = [];

  @override
  double musicVolume = 0.5;

  @override
  double soundEffectsVolume = 0.7;

  @override
  String? playbackError;

  @override
  Future<void> startMusic() async {}

  @override
  Future<void> setMusicVolume(double volume) async {}

  @override
  Future<void> playSoundEffect(SoundEffect effect) async {
    effects.add(effect);
  }

  @override
  void setSoundEffectsVolume(double volume) {}
}

void main() {
  Future<_FakeSoundSettingsController> pumpEndlessPractice(
    WidgetTester tester,
  ) async {
    final soundSettings = _FakeSoundSettingsController();
    await tester.pumpWidget(
      MaterialApp(
        home: EndlessPracticePage(
          letters: const ['A'],
          soundSettings: soundSettings,
        ),
      ),
    );
    return soundSettings;
  }

  testWidgets('plays the success sound when a sign is completed', (
    WidgetTester tester,
  ) async {
    final soundSettings = await pumpEndlessPractice(tester);

    await tester.tap(find.text('Done'));
    await tester.pump();

    expect(soundSettings.effects, [SoundEffect.success]);
  });

  testWidgets('plays the mistake sound when more practice is needed', (
    WidgetTester tester,
  ) async {
    final soundSettings = await pumpEndlessPractice(tester);

    await tester.tap(find.text('I need more practice'));
    await tester.pump();

    expect(soundSettings.effects, [SoundEffect.mistake]);
  });
}
