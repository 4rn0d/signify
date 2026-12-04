import 'package:flutter/material.dart';

import '../../services/audio_settings_service.dart';
import '../../exercises/exercise_widgets.dart';
import '../../widgets/barrel_progress.dart';

class PracticeQuestionPage extends StatelessWidget {
  const PracticeQuestionPage({
    required this.title,
    required this.questionNumber,
    required this.questionCount,
    this.progress,
    this.xpGain = 0,
    this.xpGainTrigger = 0,
    required this.score,
    required this.questionContent,
    required this.answered,
    required this.isCorrect,
    required this.feedback,
    required this.saving,
    required this.canConfirm,
    this.onConfirm,
    this.confirmLabel = 'Check answer',
    required this.continueLabel,
    required this.onContinue,
    this.walkthroughTargetKey,
    super.key,
  });

  final String title;
  final int questionNumber;
  final int questionCount;

  /// How full the progress barrel is (0–1). Defaults to the question number.
  final double? progress;

  /// XP shown beside the barrel each time [xpGainTrigger] changes.
  final int xpGain;
  final int xpGainTrigger;
  final int score;
  final Widget questionContent;
  final bool answered;
  final bool isCorrect;
  final String feedback;
  final bool saving;
  final bool canConfirm;
  final VoidCallback? onConfirm;
  final String confirmLabel;
  final String continueLabel;
  final VoidCallback onContinue;
  final GlobalKey? walkthroughTargetKey;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(title)),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 930),
            child: Padding(
              padding: const EdgeInsets.all(24),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _PracticeProgress(
                    questionNumber: questionNumber,
                    questionCount: questionCount,
                    progress: progress ?? questionNumber / questionCount,
                    xpGain: xpGain,
                    xpGainTrigger: xpGainTrigger,
                    score: score,
                  ),
                  const SizedBox(height: 20),
                  Expanded(
                    child: KeyedSubtree(
                      key: walkthroughTargetKey,
                      child: questionContent,
                    ),
                  ),
                  const SizedBox(height: 12),
                  _PracticeConfirmation(
                    answered: answered,
                    isCorrect: isCorrect,
                    feedback: feedback,
                    saving: saving,
                    canConfirm: canConfirm,
                    onConfirm: onConfirm,
                    confirmLabel: confirmLabel,
                    continueLabel: continueLabel,
                    onContinue: onContinue,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PracticeProgress extends StatelessWidget {
  const _PracticeProgress({
    required this.questionNumber,
    required this.questionCount,
    required this.progress,
    required this.xpGain,
    required this.xpGainTrigger,
    required this.score,
  });

  final int questionNumber;
  final int questionCount;
  final double progress;
  final int xpGain;
  final int xpGainTrigger;
  final int score;

  @override
  Widget build(BuildContext context) {
    return Row(
      key: const ValueKey('practice-progress'),
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'QUESTION $questionNumber OF $questionCount',
                style: Theme.of(context).textTheme.labelLarge,
              ),
              const SizedBox(height: 4),
              Text('Score $score'),
            ],
          ),
        ),
        _XpGainLabel(amount: xpGain, trigger: xpGainTrigger),
        const SizedBox(width: 8),
        BarrelProgress(
          value: progress,
          semanticsValue:
              '${(progress * questionCount).round()} of $questionCount '
              'questions done',
        ),
      ],
    );
  }
}

/// "+N XP" that pops up, drifts upward and fades out whenever [trigger]
/// changes. Plain text, no background.
class _XpGainLabel extends StatefulWidget {
  const _XpGainLabel({required this.amount, required this.trigger});

  final int amount;
  final int trigger;

  @override
  State<_XpGainLabel> createState() => _XpGainLabelState();
}

class _XpGainLabelState extends State<_XpGainLabel>
    with SingleTickerProviderStateMixin {
  late final _controller = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 1600),
  );

  // Quick pop in, hold, then fade out.
  late final _opacity = TweenSequence<double>([
    TweenSequenceItem(tween: Tween(begin: 0, end: 1), weight: 12),
    TweenSequenceItem(tween: ConstantTween(1), weight: 58),
    TweenSequenceItem(tween: Tween(begin: 1, end: 0), weight: 30),
  ]).animate(_controller);

  late final _scale = TweenSequence<double>([
    TweenSequenceItem(
      tween: Tween(
        begin: 0.6,
        end: 1.15,
      ).chain(CurveTween(curve: Curves.easeOut)),
      weight: 15,
    ),
    TweenSequenceItem(tween: Tween(begin: 1.15, end: 1), weight: 10),
    TweenSequenceItem(tween: ConstantTween(1), weight: 75),
  ]).animate(_controller);

  late final _offset = Tween<Offset>(
    begin: const Offset(0, 0.3),
    end: const Offset(0, -0.5),
  ).chain(CurveTween(curve: Curves.easeOut)).animate(_controller);

  @override
  void didUpdateWidget(covariant _XpGainLabel oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.trigger != oldWidget.trigger && widget.amount > 0) {
      _controller.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    // Decorative: the score and progress already update for screen readers.
    return ExcludeSemantics(
      child: SlideTransition(
        position: _offset,
        child: FadeTransition(
          opacity: _opacity,
          child: ScaleTransition(
            scale: _scale,
            child: Text(
              '+${widget.amount} XP',
              key: const ValueKey('xp-gain-label'),
              style: Theme.of(context).textTheme.titleLarge?.copyWith(
                color: BarrelProgress.liquidColor,
                fontWeight: FontWeight.w900,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PracticeConfirmation extends StatelessWidget {
  const _PracticeConfirmation({
    required this.answered,
    required this.isCorrect,
    required this.feedback,
    required this.saving,
    required this.canConfirm,
    required this.onConfirm,
    required this.confirmLabel,
    required this.continueLabel,
    required this.onContinue,
  });

  final bool answered;
  final bool isCorrect;
  final String feedback;
  final bool saving;
  final bool canConfirm;
  final VoidCallback? onConfirm;
  final String confirmLabel;
  final String continueLabel;
  final VoidCallback onContinue;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      key: const ValueKey('confirmation-zone'),
      height: 116,
      child: Column(
        children: [
          const Divider(height: 1),
          Expanded(
            child: AnimatedContainer(
              key: const ValueKey('confirmation-feedback-background'),
              duration: const Duration(milliseconds: 180),
              width: double.infinity,
              margin: const EdgeInsets.symmetric(horizontal: 8),
              padding: const EdgeInsets.symmetric(horizontal: 8),
              decoration: BoxDecoration(
                color: Colors.transparent,
                border: Border.all(
                  width: 2,
                  color: answered
                      ? isCorrect
                            ? practiceCorrectColor
                            : practiceIncorrectColor
                      : Colors.transparent,
                ),
                borderRadius: BorderRadius.circular(12),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  Expanded(
                    child: AnimatedSwitcher(
                      duration: const Duration(milliseconds: 200),
                      child: answered
                          ? _AnswerFeedback(
                              key: const ValueKey('answer-feedback'),
                              message: feedback,
                              isCorrect: isCorrect,
                            )
                          : const SizedBox.expand(
                              key: ValueKey('confirmation-feedback-empty'),
                            ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  SizedBox(
                    key: const ValueKey('practice-action-button'),
                    width: 180,
                    height: 48,
                    child: FilledButton(
                      style: answered
                          ? FilledButton.styleFrom(
                              backgroundColor: isCorrect
                                  ? practiceCorrectColor
                                  : practiceIncorrectColor,
                            )
                          : null,
                      onPressed: withUiPop(
                        answered
                            ? saving
                                  ? null
                                  : onContinue
                            : canConfirm
                            ? onConfirm
                            : null,
                      ),
                      child: answered
                          ? saving
                                ? const SizedBox(
                                    width: 20,
                                    height: 20,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                    ),
                                  )
                                : Text(continueLabel)
                          : Text(confirmLabel),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _AnswerFeedback extends StatelessWidget {
  const _AnswerFeedback({
    super.key,
    required this.message,
    required this.isCorrect,
  });

  final String message;
  final bool isCorrect;

  @override
  Widget build(BuildContext context) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        Icon(
          isCorrect ? Icons.check_circle_rounded : Icons.lightbulb_rounded,
          color: isCorrect ? practiceCorrectColor : practiceIncorrectColor,
        ),
        const SizedBox(width: 8),
        Expanded(
          child: Text(
            key: const ValueKey('answer-feedback-text'),
            message,
            style: TextStyle(
              color: isCorrect ? practiceCorrectColor : practiceIncorrectColor,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ],
    );
  }
}
