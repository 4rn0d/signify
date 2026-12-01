import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/services/audio_settings_service.dart';
import 'package:frontend/widgets/sound_settings_dialog.dart';

class _FakeSoundSettingsController extends ChangeNotifier
    implements SoundSettingsController {
  @override
  double musicVolume = 0.5;

  @override
  double soundEffectsVolume = 0.7;

  @override
  String? playbackError;

  int musicStartCalls = 0;
  final List<SoundEffect> effects = [];

  @override
  Future<void> startMusic() async {
    musicStartCalls++;
  }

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
  testWidgets('sound settings button opens dialog and adjusts both volumes', (
    WidgetTester tester,
  ) async {
    final settings = _FakeSoundSettingsController();
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Center(child: SoundSettingsButton(settings: settings)),
        ),
      ),
    );

    await tester.tap(find.byTooltip('Sound settings'));
    await tester.pumpAndSettle();

    expect(settings.musicStartCalls, 1);
    expect(settings.effects, [SoundEffect.uiPop]);
    expect(find.text('Sound settings'), findsOneWidget);
    expect(find.text('Background music'), findsOneWidget);
    expect(find.text('Sound effects'), findsOneWidget);

    final musicSlider = tester.widget<Slider>(
      find.byKey(const ValueKey('Background music-slider')),
    );
    final effectsSlider = tester.widget<Slider>(
      find.byKey(const ValueKey('Sound effects-slider')),
    );
    musicSlider.onChangeStart!(0.8);
    musicSlider.onChanged!(0.8);
    effectsSlider.onChangeStart!(0.2);
    effectsSlider.onChanged!(0.2);
    await tester.pump();

    expect(settings.musicVolume, 0.8);
    expect(settings.soundEffectsVolume, 0.2);
    expect(settings.effects, [
      SoundEffect.uiPop,
      SoundEffect.uiPop,
      SoundEffect.uiPop,
    ]);
  });
}
