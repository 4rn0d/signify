import 'dart:async';

import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import '../services/auth_service.dart';
import '../services/quest_service.dart';

class QuestsPage extends StatefulWidget {
  const QuestsPage({
    this.questService,
    this.soundSettings,
    this.userId,
    super.key,
  });

  final QuestRepository? questService;
  final SoundSettingsController? soundSettings;
  final String? userId;

  @override
  State<QuestsPage> createState() => _QuestsPageState();
}

class _QuestsPageState extends State<QuestsPage> {
  late final String? _uid;
  late final QuestRepository _quests;
  late final SoundSettingsController _soundSettings;
  Future<QuestProgress>? _progress;
  bool _claiming = false;
  String? _claimError;

  @override
  void initState() {
    super.initState();
    _uid = widget.userId ?? AuthService().currentUser?.uid;
    _quests = widget.questService ?? QuestService();
    _soundSettings = widget.soundSettings ?? AudioSettingsService.instance;
    if (_uid != null) _progress = _quests.loadProgress(_uid);
  }

  Future<void> _reload() async {
    final uid = _uid;
    if (uid == null) return;
    setState(() {
      _claimError = null;
      _progress = _quests.loadProgress(uid);
    });
  }

  Future<void> _claimReward() async {
    final uid = _uid;
    if (uid == null || _claiming) return;

    setState(() {
      _claiming = true;
      _claimError = null;
    });
    try {
      final claimed = await _quests.claimTenTaskReward(uid);
      if (claimed) {
        unawaited(_soundSettings.playSoundEffect(SoundEffect.achievement));
      }
      if (!mounted) return;
      setState(() {
        _claiming = false;
        if (!claimed) {
          _claimError = 'The reward was already claimed or is not ready yet.';
        }
        _progress = _quests.loadProgress(uid);
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _claiming = false;
        _claimError = 'Could not claim the reward: $error';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Quests')),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 720),
            child: Padding(
              padding: const EdgeInsets.all(24),
              child: _uid == null
                  ? const Text(
                      'Sign in to track and claim quests.',
                      textAlign: TextAlign.center,
                    )
                  : FutureBuilder<QuestProgress>(
                      future: _progress,
                      builder: (context, snapshot) {
                        if (snapshot.hasError) {
                          return _LoadError(
                            error: snapshot.error!,
                            onRetry: _reload,
                            settings: _soundSettings,
                          );
                        }
                        final progress = snapshot.data;
                        if (progress == null) {
                          return const Center(
                            child: CircularProgressIndicator(),
                          );
                        }
                        return _QuestCard(
                          progress: progress,
                          claiming: _claiming,
                          claimError: _claimError,
                          onClaim: _claimReward,
                          settings: _soundSettings,
                        );
                      },
                    ),
            ),
          ),
        ),
      ),
    );
  }
}

class _QuestCard extends StatelessWidget {
  const _QuestCard({
    required this.progress,
    required this.claiming,
    required this.claimError,
    required this.onClaim,
    required this.settings,
  });

  final QuestProgress progress;
  final bool claiming;
  final String? claimError;
  final VoidCallback onClaim;
  final SoundSettingsController settings;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final claimed = progress.rewardClaimed;
    final canClaim = progress.isComplete && !claimed && !claiming;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(Icons.task_alt, color: colors.primary, size: 32),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    'Complete 10 practice tasks',
                    style: Theme.of(context).textTheme.titleLarge,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            Text('Complete any 10 practice tasks to earn 100 XP.'),
            const SizedBox(height: 20),
            LinearProgressIndicator(value: progress.fraction),
            const SizedBox(height: 8),
            Text(
              '${progress.displayedTasks} / ${QuestProgress.taskGoal} tasks',
              textAlign: TextAlign.end,
            ),
            if (claimError != null) ...[
              const SizedBox(height: 12),
              Text(claimError!, style: TextStyle(color: colors.error)),
            ],
            const SizedBox(height: 20),
            FilledButton.icon(
              onPressed: withUiPop(
                canClaim ? onClaim : null,
                settings: settings,
              ),
              icon: claiming
                  ? const SizedBox.square(
                      dimension: 18,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : Icon(claimed ? Icons.check_rounded : Icons.card_giftcard),
              label: Text(
                claiming
                    ? 'Claiming…'
                    : claimed
                    ? 'Reward claimed'
                    : 'Claim 100 XP',
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _LoadError extends StatelessWidget {
  const _LoadError({
    required this.error,
    required this.onRetry,
    required this.settings,
  });

  final Object error;
  final VoidCallback onRetry;
  final SoundSettingsController settings;

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text('Could not load quests: $error', textAlign: TextAlign.center),
        const SizedBox(height: 16),
        OutlinedButton(
          onPressed: withUiPop(onRetry, settings: settings),
          child: const Text('Retry'),
        ),
      ],
    );
  }
}
