import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:frontend/services/auth_service.dart';
import 'package:frontend/services/profile_stats_service.dart';
import 'package:frontend/services/user_profile_service.dart';

class MapHud extends StatefulWidget {
  const MapHud({this.walkthroughActive, this.onReplayWalkthrough, super.key});

  final ValueListenable<bool>? walkthroughActive;
  final VoidCallback? onReplayWalkthrough;

  @override
  State<MapHud> createState() => _MapHudState();
}

class _MapHudState extends State<MapHud> {
  late final Future<UserProfile>? _profile;
  late final Stream<UserProfile>? _profileUpdates;
  late final Stream<int>? _streakUpdates;

  @override
  void initState() {
    super.initState();
    final user = AuthService().currentUser;
    final profileService = UserProfileService();
    _streakUpdates = user == null
        ? null
        : ProfileStatsService().watchCurrentStreak(user.uid);
    if (user == null) {
      _profile = null;
      _profileUpdates = null;
    } else {
      final profile = profileService.loadOrCreateProfile(user);
      _profile = profile;
      _profileUpdates = profile.asStream().asyncExpand(
        (_) => profileService.watchProfile(user),
      );
    }
  }

  String _streakValue(AsyncSnapshot<int> snapshot) {
    if (_streakUpdates == null) return '—';
    if (snapshot.hasError) return '!';
    return snapshot.data?.toString() ?? '…';
  }

  String _streakTooltip(AsyncSnapshot<int> snapshot) {
    if (_streakUpdates == null) return 'No signed-in profile';
    if (snapshot.hasError) return 'Could not load streak: ${snapshot.error}';
    final days = snapshot.data;
    if (days == null) return 'Daily streak';
    return 'Daily streak: ${days == 1 ? '1 day' : '$days days'}';
  }

  String _xpValue(AsyncSnapshot<UserProfile> snapshot) {
    if (_profile == null) return '—';
    if (snapshot.hasError) return '!';
    if (snapshot.connectionState == ConnectionState.waiting) return '…';
    final profile = snapshot.data;
    return profile == null ? '!' : '${profile.exp}';
  }

  String _xpTooltip(AsyncSnapshot<UserProfile> snapshot) {
    if (_profile == null) return 'No signed-in profile';
    if (snapshot.hasError) return 'Could not load XP: ${snapshot.error}';
    if (snapshot.data == null) return 'Profile data unavailable';
    return 'Experience points';
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Stack(
      children: [
        Align(
          alignment: Alignment.topLeft,
          child: SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Row(
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: colors.surface,
                      border: Border.all(color: colors.primary, width: 5),
                      borderRadius: BorderRadius.circular(8),
                      boxShadow: const [
                        BoxShadow(
                          color: Color(0x55000000),
                          blurRadius: 8,
                          offset: Offset(2, 4),
                        ),
                      ],
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.auto_awesome_outlined,
                          color: colors.primary,
                        ),
                        const SizedBox(width: 10),
                        Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            StreamBuilder<UserProfile>(
                              stream: _profileUpdates,
                              builder: (context, snapshot) {
                                return Tooltip(
                                  message: _xpTooltip(snapshot),
                                  child: Text(
                                    _xpValue(snapshot),
                                    style: Theme.of(context)
                                        .textTheme
                                        .labelLarge,
                                  ),
                                );
                              },
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  SizedBox(width: 10),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: colors.surface,
                      border: Border.all(color: colors.primary, width: 5),
                      borderRadius: BorderRadius.circular(8),
                      boxShadow: const [
                        BoxShadow(
                          color: Color(0x55000000),
                          blurRadius: 8,
                          offset: Offset(2, 4),
                        ),
                      ],
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.local_fire_department_outlined,
                          color: colors.primary,
                        ),
                        const SizedBox(width: 10),
                        Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            StreamBuilder<int>(
                              stream: _streakUpdates,
                              builder: (context, snapshot) {
                                return Tooltip(
                                  message: _streakTooltip(snapshot),
                                  child: Text(
                                    _streakValue(snapshot),
                                    style: Theme.of(context)
                                        .textTheme
                                        .labelLarge,
                                  ),
                                );
                              },
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        if (widget.walkthroughActive != null &&
            widget.onReplayWalkthrough != null)
          Align(
            alignment: Alignment.bottomLeft,
            child: SafeArea(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: ValueListenableBuilder<bool>(
                  valueListenable: widget.walkthroughActive!,
                  builder: (context, active, _) {
                    if (active) return const SizedBox.shrink();
                    return OutlinedButton.icon(
                      onPressed: widget.onReplayWalkthrough,
                      icon: const Icon(Icons.replay_rounded),
                      label: const Text('Replay walkthrough'),
                      style: OutlinedButton.styleFrom(
                        backgroundColor: colors.surface,
                      ),
                    );
                  },
                ),
              ),
            ),
          ),
        // The settings button is drawn app-wide by GlobalSettingsButton.
      ],
    );
  }
}
