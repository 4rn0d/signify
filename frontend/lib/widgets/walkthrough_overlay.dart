import 'package:flutter/material.dart';

import '../theme/app_theme.dart';
import 'gragas_avatar.dart';

class WalkthroughOverlay extends StatefulWidget {
  const WalkthroughOverlay({
    required this.step,
    required this.targetKey,
    required this.onNext,
    required this.onSkip,
    this.mascotBuilder,
    super.key,
  });

  final int step;
  final GlobalKey? targetKey;
  final VoidCallback onNext;
  final VoidCallback onSkip;
  final Widget Function()? mascotBuilder;

  @override
  State<WalkthroughOverlay> createState() => _WalkthroughOverlayState();
}

class _WalkthroughOverlayState extends State<WalkthroughOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _pulse = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 900),
  )..repeat(reverse: true);

  static const _steps = [
    (
      title: 'Welcome to Signify',
      description: 'Tap the highlighted Profile marker to see your progress.',
      nextLabel: null,
    ),
    (
      title: 'Your profile',
      description:
          'Check your level, XP, practice streak, and learning progress here.',
      nextLabel: 'Back to tavern',
    ),
    (
      title: 'Daily quests',
      description: 'Tap the highlighted quest board in the tavern.',
      nextLabel: null,
    ),
    (
      title: 'Daily quests',
      description:
          'Complete these daily challenges and claim XP rewards. They refresh each day.',
      nextLabel: 'Back to tavern',
    ),
    (
      title: 'Leaderboard',
      description: 'Tap the highlighted leaderboard to compare XP with others.',
      nextLabel: null,
    ),
    (
      title: 'Leaderboard',
      description:
          'See the top learners and where you rank. Your XP comes from practice and quests.',
      nextLabel: 'Back to tavern',
    ),
    (
      title: 'Focused practice',
      description: 'Tap Gragas to practice the letters you are learning.',
      nextLabel: null,
    ),
    (
      title: 'Practice with Gragas',
      description:
          'Work through a short set of letter exercises. Gragas celebrates your correct answers.',
      nextLabel: 'Back to tavern',
    ),
    (
      title: 'The kitchen',
      description: 'Tap the highlighted door to enter the kitchen.',
      nextLabel: null,
    ),
    (
      title: 'Your alphabet cookbook',
      description:
          'Tap the highlighted cookbook to browse all 26 ASL letters and revisit their signs.',
      nextLabel: null,
    ),
    (
      title: 'The alphabet library',
      description:
          'Each card shows a letter and its sign. Choose any letter whenever you want to practice it.',
      nextLabel: 'Back to tavern',
    ),
    (
      title: 'Endless practice with Garen',
      description: 'Tap Garen to practice letters one by one.',
      nextLabel: null,
    ),
    (
      title: 'Endless practice',
      description:
          'Practice the alphabet at your own pace. The sign stays visible while you try it with your camera.',
      nextLabel: 'Finish tour',
    ),
  ];

  @override
  void dispose() {
    _pulse.dispose();
    super.dispose();
  }

  Rect? _targetRect() {
    final renderObject = widget.targetKey?.currentContext?.findRenderObject();
    if (renderObject is! RenderBox || !renderObject.hasSize) return null;
    return renderObject.localToGlobal(Offset.zero) & renderObject.size;
  }

  @override
  Widget build(BuildContext context) {
    final step = _steps[widget.step.clamp(0, _steps.length - 1)];
    final targetRect = _targetRect();

    return Stack(
      children: [
        if (targetRect != null)
          Positioned.fill(
            child: IgnorePointer(
              child: AnimatedBuilder(
                animation: _pulse,
                builder: (context, _) => CustomPaint(
                  painter: _WalkthroughSpotlightPainter(
                    targetRect: targetRect,
                    pulse: _pulse.value,
                  ),
                ),
              ),
            ),
          ),
        Align(
          alignment: widget.step == 7 || widget.step == 10 || widget.step == 12
              ? Alignment.topCenter
              : Alignment.bottomCenter,
          child: SafeArea(
            minimum: const EdgeInsets.all(16),
            child: LayoutBuilder(
              builder: (context, constraints) {
                final compact = constraints.maxWidth < 390;
                final mascotSize = compact ? 64.0 : 92.0;
                final mascot =
                    widget.mascotBuilder?.call() ??
                    const GragasAvatar(animation: GragasAnimation.walk);
                final intro = Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Gragas  ·  Step ${widget.step + 1} of ${_steps.length}',
                      style: Theme.of(context).textTheme.labelMedium?.copyWith(
                        color: TavernPalette.ink,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      step.title,
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(
                        color: TavernPalette.ink,
                      ),
                    ),
                    Text(
                      step.description,
                      style: Theme.of(
                        context,
                      ).textTheme.bodySmall?.copyWith(color: TavernPalette.ink),
                    ),
                  ],
                );
                final actions = Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(
                      style: TextButton.styleFrom(
                        padding: const EdgeInsets.symmetric(horizontal: 8),
                      ),
                      onPressed: widget.onSkip,
                      child: Text(compact ? 'Skip' : 'Skip tour'),
                    ),
                    if (step.nextLabel case final nextLabel?) ...[
                      const SizedBox(width: 8),
                      FilledButton(
                        style: FilledButton.styleFrom(
                          padding: const EdgeInsets.symmetric(horizontal: 12),
                        ),
                        onPressed: widget.onNext,
                        child: Text(
                          compact && nextLabel == 'Back to tavern'
                              ? 'Back'
                              : nextLabel,
                        ),
                      ),
                    ],
                  ],
                );
                return ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 620),
                  child: Card(
                    color: TavernPalette.parchment,
                    elevation: 12,
                    child: Padding(
                      padding: const EdgeInsets.all(12),
                      child: compact
                          ? Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Row(
                                  children: [
                                    SizedBox.square(
                                      dimension: mascotSize,
                                      child: mascot,
                                    ),
                                    const SizedBox(width: 8),
                                    Expanded(child: intro),
                                  ],
                                ),
                                const SizedBox(height: 4),
                                actions,
                              ],
                            )
                          : Row(
                              children: [
                                SizedBox.square(
                                  dimension: mascotSize,
                                  child: mascot,
                                ),
                                const SizedBox(width: 8),
                                Expanded(
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      intro,
                                      const SizedBox(height: 8),
                                      actions,
                                    ],
                                  ),
                                ),
                              ],
                            ),
                    ),
                  ),
                );
              },
            ),
          ),
        ),
      ],
    );
  }
}

class _WalkthroughSpotlightPainter extends CustomPainter {
  const _WalkthroughSpotlightPainter({
    required this.targetRect,
    required this.pulse,
  });

  final Rect targetRect;
  final double pulse;

  @override
  void paint(Canvas canvas, Size size) {
    final spotlight = RRect.fromRectAndRadius(
      targetRect.inflate(6),
      const Radius.circular(14),
    );
    final dim = Path()
      ..fillType = PathFillType.evenOdd
      ..addRect(Offset.zero & size)
      ..addRRect(spotlight);
    canvas.drawPath(dim, Paint()..color = const Color(0xB8000000));
    canvas.drawRRect(
      spotlight,
      Paint()
        ..color = TavernPalette.brass
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3 + pulse * 2,
    );
  }

  @override
  bool shouldRepaint(_WalkthroughSpotlightPainter oldDelegate) =>
      targetRect != oldDelegate.targetRect || pulse != oldDelegate.pulse;
}
