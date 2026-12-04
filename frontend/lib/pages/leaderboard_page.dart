import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import '../services/auth_service.dart';
import '../services/profile_stats_service.dart';
import '../services/user_profile_service.dart';
import '../theme/app_theme.dart';
import '../widgets/avatar_options.dart';

class LeaderboardPage extends StatefulWidget {
  const LeaderboardPage({
    super.key,
    this.statsService,
    this.profileService,
    this.walkthroughTargetKey,
  });

  final ProfileStatsService? statsService;
  final UserProfileService? profileService;
  final GlobalKey? walkthroughTargetKey;

  @override
  State<LeaderboardPage> createState() => _LeaderboardPageState();
}

class _LeaderboardPageState extends State<LeaderboardPage> {
  late final _stats = widget.statsService ?? ProfileStatsService();
  late final _profiles = widget.profileService ?? UserProfileService();
  late Future<List<LeaderboardEntry>> _entries = _load();

  Future<List<LeaderboardEntry>> _load() async {
    final user = AuthService().currentUser;
    if (user == null) throw StateError('No signed-in user was found.');
    // Makes sure the user's own profile exists so they appear in the ranking.
    final profile = await _profiles.loadOrCreateProfile(user);
    return _stats.loadLeaderboard(
      uid: user.uid,
      currentUserName: profile.displayName,
    );
  }

  void _refresh() {
    // Block body on purpose: an arrow would return the Future to setState.
    setState(() {
      _entries = _load();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Leaderboard'),
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            tooltip: 'Refresh',
            onPressed: withUiPop(_refresh),
          ),
          const SizedBox(width: 8),
        ],
      ),
      body: FutureBuilder<List<LeaderboardEntry>>(
        future: _entries,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }
          if (snapshot.hasError) {
            return Center(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      'Could not load leaderboard: ${snapshot.error}',
                      textAlign: TextAlign.center,
                    ),
                    const SizedBox(height: 16),
                    FilledButton.icon(
                      onPressed: withUiPop(_refresh),
                      icon: const Icon(Icons.refresh),
                      label: const Text('Try again'),
                    ),
                  ],
                ),
              ),
            );
          }

          final entries = snapshot.data ?? const <LeaderboardEntry>[];
          LeaderboardEntry? me;
          for (final entry in entries) {
            if (entry.isCurrentUser) me = entry;
          }

          return SingleChildScrollView(
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 620),
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Card(
                    key: widget.walkthroughTargetKey,
                    margin: EdgeInsets.zero,
                    child: Padding(
                      padding: const EdgeInsets.all(20),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Text(
                            'Top players by XP',
                            style: Theme.of(context).textTheme.titleLarge
                                ?.copyWith(fontWeight: FontWeight.bold),
                          ),
                          if (me != null) ...[
                            const SizedBox(height: 4),
                            Text(
                              'You are #${me.rank} with ${me.exp} XP',
                              style: Theme.of(context).textTheme.bodyMedium
                                  ?.copyWith(
                                    color: Theme.of(
                                      context,
                                    ).colorScheme.onSurfaceVariant,
                                  ),
                            ),
                          ],
                          const SizedBox(height: 16),
                          LeaderboardList(entries: entries),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class LeaderboardList extends StatelessWidget {
  const LeaderboardList({super.key, required this.entries});

  final List<LeaderboardEntry> entries;

  // Deep enough to read on the tan rows.
  static const _medalColors = [
    Color(0xFFD4A017), // gold
    Color(0xFF7D8A94), // silver
    Color(0xFFA8652E), // bronze
  ];

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    if (entries.isEmpty) {
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 24),
        child: Text(
          'No players yet.',
          textAlign: TextAlign.center,
          style: theme.textTheme.bodyMedium?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
      );
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (var i = 0; i < entries.length; i++) ...[
          // The current user is shown below the top list with their real
          // rank, so show a gap marker when ranks are not consecutive.
          if (i > 0 && entries[i].rank > entries[i - 1].rank + 1)
            Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Text(
                '⋮',
                textAlign: TextAlign.center,
                style: theme.textTheme.titleMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ),
          _LeaderboardRow(entry: entries[i]),
        ],
      ],
    );
  }
}

class _LeaderboardRow extends StatelessWidget {
  const _LeaderboardRow({required this.entry});

  final LeaderboardEntry entry;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final avatar = avatarOptionFor(entry.iconId);
    final isMe = entry.isCurrentUser;
    final textColor = isMe ? colors.onPrimaryContainer : colors.onSurface;

    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: isMe ? colors.primaryContainer : colors.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: isMe ? TavernPalette.brass : colors.outlineVariant,
          width: isMe ? 2 : 1.5,
        ),
      ),
      child: Row(
        children: [
          SizedBox(
            width: 32,
            child: entry.rank <= 3
                ? Icon(
                    Icons.workspace_premium,
                    color: LeaderboardList._medalColors[entry.rank - 1],
                  )
                : Text(
                    '${entry.rank}',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.titleMedium?.copyWith(
                      color: textColor,
                    ),
                  ),
          ),
          const SizedBox(width: 8),
          CircleAvatar(
            radius: 16,
            backgroundColor: avatar.color,
            child: Icon(avatar.icon, size: 18, color: Colors.white),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              entry.isCurrentUser ? '${entry.name} (you)' : entry.name,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodyLarge?.copyWith(
                color: textColor,
                fontWeight: isMe ? FontWeight.bold : FontWeight.normal,
              ),
            ),
          ),
          Text(
            '${entry.exp} XP',
            style: theme.textTheme.labelLarge?.copyWith(
              color: textColor,
              fontWeight: FontWeight.bold,
            ),
          ),
        ],
      ),
    );
  }
}
