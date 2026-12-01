import 'dart:async';

import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import '../theme/app_theme.dart';

void showSoundSettingsDialog(
  BuildContext context, {
  SoundSettingsController? settings,
}) {
  final controller = settings ?? AudioSettingsService.instance;
  unawaited(controller.startMusic());
  showGeneralDialog<void>(
    context: context,
    barrierDismissible: true,
    barrierLabel: 'Dismiss sound settings',
    barrierColor: Colors.black54,
    transitionDuration: const Duration(milliseconds: 260),
    pageBuilder: (context, _, _) => SoundSettingsDialog(settings: controller),
    transitionBuilder: (context, animation, secondaryAnimation, child) {
      final curved = CurvedAnimation(
        parent: animation,
        curve: Curves.easeOutCubic,
        reverseCurve: Curves.easeInCubic,
      );
      return FadeTransition(
        opacity: curved,
        child: SlideTransition(
          position: Tween<Offset>(
            begin: const Offset(0, 0.18),
            end: Offset.zero,
          ).animate(curved),
          child: child,
        ),
      );
    },
  );
}

class SoundSettingsButton extends StatelessWidget {
  const SoundSettingsButton({this.settings, super.key});

  final SoundSettingsController? settings;

  @override
  Widget build(BuildContext context) {
    return IconButton(
      tooltip: 'Sound settings',
      onPressed: withUiPop(
        () => showSoundSettingsDialog(context, settings: settings),
        settings: settings,
      ),
      icon: const Icon(Icons.settings_outlined),
    );
  }
}

class SoundSettingsDialog extends StatelessWidget {
  const SoundSettingsDialog({required this.settings, super.key});

  final SoundSettingsController settings;

  @override
  Widget build(BuildContext context) {
    return Dialog(
      backgroundColor: TavernPalette.parchment,
      insetPadding: const EdgeInsets.symmetric(horizontal: 24, vertical: 24),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(
          color: TavernPalette.wood.withValues(alpha: 0.4),
          width: 1.5,
        ),
      ),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 16, 24, 24),
          child: AnimatedBuilder(
            animation: settings,
            builder: (context, _) => Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        'Sound settings',
                        style: Theme.of(context).textTheme.headlineSmall,
                      ),
                    ),
                    IconButton(
                      tooltip: 'Close settings',
                      onPressed: withUiPop(
                        () => Navigator.of(context).pop(),
                        settings: settings,
                      ),
                      icon: const Icon(Icons.close),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                _VolumeSlider(
                  key: const ValueKey('music-volume'),
                  icon: Icons.music_note,
                  label: 'Background music',
                  value: settings.musicVolume,
                  onChanged: (value) =>
                      unawaited(settings.setMusicVolume(value)),
                  onChangeStart: (_) =>
                      unawaited(settings.playSoundEffect(SoundEffect.uiPop)),
                ),
                const SizedBox(height: 12),
                _VolumeSlider(
                  key: const ValueKey('sound-effects-volume'),
                  icon: Icons.graphic_eq,
                  label: 'Sound effects',
                  value: settings.soundEffectsVolume,
                  onChanged: settings.setSoundEffectsVolume,
                  onChangeStart: (_) =>
                      unawaited(settings.playSoundEffect(SoundEffect.uiPop)),
                ),
                if (settings.playbackError case final error?) ...[
                  const SizedBox(height: 12),
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Icon(
                        Icons.warning_amber_rounded,
                        color: TavernPalette.wood,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          error,
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ),
                      TextButton(
                        onPressed: withUiPop(
                          () => unawaited(settings.startMusic()),
                          settings: settings,
                        ),
                        child: const Text('Retry'),
                      ),
                    ],
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _VolumeSlider extends StatelessWidget {
  const _VolumeSlider({
    required this.icon,
    required this.label,
    required this.value,
    required this.onChanged,
    required this.onChangeStart,
    super.key,
  });

  final IconData icon;
  final String label;
  final double value;
  final ValueChanged<double> onChanged;
  final ValueChanged<double> onChangeStart;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            Icon(icon, color: TavernPalette.wood),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                label,
                style: Theme.of(context).textTheme.titleMedium,
              ),
            ),
            Text('${(value * 100).round()}%'),
          ],
        ),
        Slider(
          key: ValueKey('$label-slider'),
          value: value,
          min: 0,
          max: 1,
          divisions: 20,
          label: '${(value * 100).round()}%',
          onChangeStart: onChangeStart,
          onChanged: onChanged,
        ),
      ],
    );
  }
}
