import 'dart:async';

import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import '../services/auth_service.dart';
import '../services/quest_service.dart';
import '../widgets/liquid_progress_bar.dart';

class QuestsPage extends StatefulWidget {
  const QuestsPage({
    this.questService,
    this.soundSettings,
    this.userId,
    this.walkthroughTargetKey,
    super.key,
  });

  final QuestRepository? questService;
  final SoundSettingsController? soundSettings;
  final String? userId;
  final GlobalKey? walkthroughTargetKey;

  @override
  State<QuestsPage> createState() => _QuestsPageState();
}

class _QuestsPageState extends State<QuestsPage> with WidgetsBindingObserver {
  late final String? _uid;
  late final QuestRepository _quests;
  late final SoundSettingsController _soundSettings;
  Future<QuestBoard>? _board;
  Timer? _dailyRefreshTimer;
  String? _claimingId;
  String? _claimError;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _uid = widget.userId ?? AuthService().currentUser?.uid;
    _quests = widget.questService ?? QuestService();
    _soundSettings = widget.soundSettings ?? AudioSettingsService.instance;
    final uid = _uid;
    if (uid != null) _board = _quests.loadQuests(uid);
    _scheduleDailyRefresh();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _dailyRefreshTimer?.cancel();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) unawaited(_reload());
  }

  void _scheduleDailyRefresh() {
    final now = DateTime.now();
    final nextDay = DateTime(now.year, now.month, now.day + 1);
    _dailyRefreshTimer = Timer(nextDay.difference(now), () {
      if (!mounted) return;
      unawaited(_reload());
      _scheduleDailyRefresh();
    });
  }

  Future<void> _reload() async {
    final uid = _uid;
    if (uid == null) return;
    setState(() {
      _claimError = null;
      _board = _quests.loadQuests(uid);
    });
  }

  Future<void> _claim(String claimId) async {
    final uid = _uid;
    if (uid == null || _claimingId != null) return;

    setState(() {
      _claimingId = claimId;
      _claimError = null;
    });
    try {
      final claimed = await _quests.claimQuest(uid, claimId);
      if (claimed) {
        unawaited(_soundSettings.playSoundEffect(SoundEffect.achievement));
      }
      if (!mounted) return;
      setState(() {
        _claimingId = null;
        if (!claimed) {
          _claimError = 'This reward was already claimed or is not ready yet.';
        }
        _board = _quests.loadQuests(uid);
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _claimingId = null;
        _claimError = 'Could not claim the reward: $error';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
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
                  : FutureBuilder<QuestBoard>(
                      future: _board,
                      builder: (context, snapshot) {
                        if (snapshot.hasError) {
                          return _LoadError(
                            error: snapshot.error!,
                            onRetry: _reload,
                            settings: _soundSettings,
                          );
                        }
                        final board = snapshot.data;
                        if (board == null) {
                          return const Center(
                            child: CircularProgressIndicator(),
                          );
                        }
                        return SingleChildScrollView(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              if (_claimError != null) ...[
                                Text(
                                  _claimError!,
                                  textAlign: TextAlign.center,
                                  style: TextStyle(color: colors.error),
                                ),
                                const SizedBox(height: 8),
                              ],
                              _SectionHeading(
                                title: 'Daily quests',
                                subtitle:
                                    'A fresh set of challenges every day.',
                              ),
                              for (
                                var index = 0;
                                index < board.dailyQuests.length;
                                index++
                              )
                                _QuestCard(
                                  key: index == 0
                                      ? widget.walkthroughTargetKey
                                      : null,
                                  quest: board.dailyQuests[index],
                                  claiming:
                                      _claimingId ==
                                      board.dailyQuests[index].claimId,
                                  onClaim: _claim,
                                  settings: _soundSettings,
                                ),
                              _QuestCard(
                                quest: QuestItem(
                                  id: board.dailyBonus.id,
                                  claimId: board.dailyBonus.claimId,
                                  title: board.dailyBonus.title,
                                  description: board.dailyBonus.description,
                                  progress: board.dailyBonus.progress,
                                  goal: board.dailyBonus.goal,
                                  rewardXp: board.dailyBonus.rewardXp,
                                  isComplete: board.dailyBonus.isComplete,
                                  isClaimed: board.dailyBonus.isClaimed,
                                  progressDetail:
                                      '${board.dailyBonus.progress} / 3 daily quests claimed',
                                ),
                                claiming:
                                    _claimingId == board.dailyBonus.claimId,
                                onClaim: _claim,
                                settings: _soundSettings,
                              ),
                              const SizedBox(height: 12),
                              _SectionHeading(
                                title: 'Permanent achievements',
                                subtitle:
                                    'Complete each achievement once for a larger XP reward.',
                              ),
                              for (final quest in board.achievements)
                                _QuestCard(
                                  quest: quest,
                                  claiming: _claimingId == quest.claimId,
                                  onClaim: _claim,
                                  settings: _soundSettings,
                                ),
                            ],
                          ),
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

class _SectionHeading extends StatelessWidget {
  const _SectionHeading({required this.title, required this.subtitle});

  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(bottom: 12, top: 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: theme.textTheme.headlineSmall),
          const SizedBox(height: 4),
          Text(
            subtitle,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}

class _QuestCard extends StatelessWidget {
  const _QuestCard({
    super.key,
    required this.quest,
    required this.claiming,
    required this.onClaim,
    required this.settings,
  });

  final QuestItem quest;
  final bool claiming;
  final ValueChanged<String> onClaim;
  final SoundSettingsController settings;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Card(
      margin: const EdgeInsets.only(bottom: 10),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(
                  quest.isClaimed ? Icons.task_alt : Icons.flag_outlined,
                  color: quest.isComplete ? colors.primary : colors.secondary,
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    quest.title,
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                ),
                Text(
                  '+${quest.rewardXp} XP',
                  style: Theme.of(context).textTheme.labelLarge?.copyWith(
                    color: colors.primary,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(quest.description),
            const SizedBox(height: 12),
            LiquidProgressBar(value: quest.fraction),
            const SizedBox(height: 6),
            Text(
              quest.progressDetail ?? '${quest.progress} / ${quest.goal}',
              textAlign: TextAlign.end,
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 10),
            Align(
              alignment: Alignment.centerRight,
              child: FilledButton.icon(
                onPressed: withUiPop(
                  quest.canClaim && !claiming
                      ? () => onClaim(quest.claimId)
                      : null,
                  settings: settings,
                ),
                icon: claiming
                    ? const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : Icon(
                        quest.isClaimed
                            ? Icons.check_rounded
                            : Icons.card_giftcard,
                      ),
                label: Text(
                  claiming
                      ? 'Claiming…'
                      : quest.isClaimed
                      ? 'Claimed'
                      : 'Claim ${quest.rewardXp} XP',
                ),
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
