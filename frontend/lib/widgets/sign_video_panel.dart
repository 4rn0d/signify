import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:url_launcher/url_launcher.dart';
import 'package:youtube_player_iframe/youtube_player_iframe.dart';

import '../models/sign_videos.dart';
import 'windows_youtube_player.dart';

/// Shows how to make a sign: its ASL-LEX reference video (models/sign_videos.dart),
/// muted, looping and slowed to [signVideoSpeed]. With several videos (a word signed two ways), a toggle
/// switches between them.
///
/// The player is YouTube's own, embedded: the video is never copied. On web,
/// Android, iOS and macOS it is youtube_player_iframe; on Windows, a WebView2
/// (WindowsYouTubePlayer). Where neither works (Linux, or WebView2 missing),
/// the panel shows the video's thumbnail and opens it on YouTube.
class SignVideoPanel extends StatefulWidget {
  const SignVideoPanel({required this.videoIds, this.embedded, super.key})
    : assert(videoIds.length > 0);

  final List<String> videoIds;

  /// Embed the player (true) or show a thumbnail link (false); by default,
  /// whatever this platform supports. Tests pass false.
  final bool? embedded;

  static bool get platformCanEmbed => kIsWeb || _isWindows || _iframePlatform;

  static bool get _isWindows =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.windows;

  static bool get _iframePlatform =>
      kIsWeb ||
      defaultTargetPlatform == TargetPlatform.android ||
      defaultTargetPlatform == TargetPlatform.iOS ||
      defaultTargetPlatform == TargetPlatform.macOS;

  @override
  State<SignVideoPanel> createState() => _SignVideoPanelState();
}

class _SignVideoPanelState extends State<SignVideoPanel> {
  int _variant = 0;
  YoutubePlayerController? _controller;
  StreamSubscription<YoutubePlayerValue>? _loop;
  StreamSubscription<YoutubeVideoState>? _nearEnd;

  bool get _embedded => widget.embedded ?? SignVideoPanel.platformCanEmbed;
  bool get _useWindowsPlayer => _embedded && SignVideoPanel._isWindows;
  bool get _useIframePlayer =>
      _embedded && !SignVideoPanel._isWindows && SignVideoPanel._iframePlatform;
  String get _videoId => widget.videoIds[_variant];

  @override
  void initState() {
    super.initState();
    if (_useIframePlayer) _createPlayer();
  }

  @override
  void didUpdateWidget(SignVideoPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    // A new word: same player, new video (no reload, so it starts faster).
    if (!listEquals(oldWidget.videoIds, widget.videoIds)) {
      _variant = 0;
      unawaited(_controller?.loadVideoById(videoId: _videoId));
    }
  }

  @override
  void dispose() {
    _disposePlayer();
    super.dispose();
  }

  void _createPlayer() {
    final controller = YoutubePlayerController.fromVideoId(
      videoId: _videoId,
      autoPlay: true,
      // No controls and no pointer events: YouTube's title bar and buttons
      // stay off the sign.
      params: const YoutubePlayerParams(
        mute: true,
        showControls: false,
        pointerEvents: PointerEvents.none,
        showFullscreenButton: false,
        strictRelatedVideos: true,
        enableCaption: false,
        playsInline: true,
      ),
    );
    // The speed can only be set once the video plays, and a reload resets
    // it. The iframe's own loop only applies to playlists, and reaching the
    // end brings up YouTube's end screen: loop a moment before the end.
    _nearEnd = controller.videoStateStream.listen((state) {
      final duration = controller.metadata.duration;
      if (duration > Duration.zero &&
          state.position >= duration - const Duration(milliseconds: 200)) {
        unawaited(controller.seekTo(seconds: 0, allowSeekAhead: true));
      }
    });
    _loop = controller.stream.listen((value) {
      if (value.playerState == PlayerState.playing &&
          value.playbackRate != signVideoSpeed) {
        unawaited(controller.setPlaybackRate(signVideoSpeed));
      } else if (value.playerState == PlayerState.ended) {
        unawaited(controller.seekTo(seconds: 0, allowSeekAhead: true));
        unawaited(controller.playVideo());
      }
    });
    _controller = controller;
  }

  void _disposePlayer() {
    unawaited(_loop?.cancel());
    unawaited(_nearEnd?.cancel());
    unawaited(_controller?.close());
    _loop = null;
    _nearEnd = null;
    _controller = null;
  }

  void _showVariant(int index) {
    if (index == _variant) return;
    setState(() => _variant = index);
    unawaited(_controller?.loadVideoById(videoId: _videoId));
  }

  Future<void> _openOnYouTube() async {
    final url = Uri.https('www.youtube.com', '/watch', {'v': _videoId});
    bool opened;
    try {
      opened = await launchUrl(url, mode: LaunchMode.externalApplication);
    } on PlatformException {
      // E.g. the plugin is missing after a hot restart: needs a full rebuild.
      opened = false;
    }
    if (!opened && mounted) {
      ScaffoldMessenger.maybeOf(
        context,
      )?.showSnackBar(const SnackBar(content: Text('Could not open YouTube.')));
    }
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final controller = _controller;

    return Column(
      key: const ValueKey('sign-video-panel'),
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ClipRRect(
          borderRadius: BorderRadius.circular(12),
          child: AspectRatio(
            aspectRatio: 16 / 9,
            child: controller != null
                ? YoutubePlayer(
                    controller: controller,
                    enableFullScreenOnVerticalDrag: false,
                  )
                : _useWindowsPlayer
                ? WindowsYouTubePlayer(
                    videoId: _videoId,
                    placeholder: _Still(videoId: _videoId),
                    fallback: _Thumbnail(
                      videoId: _videoId,
                      onTap: _openOnYouTube,
                    ),
                  )
                : _Thumbnail(videoId: _videoId, onTap: _openOnYouTube),
          ),
        ),
        if (widget.videoIds.length > 1) ...[
          const SizedBox(height: 6),
          SegmentedButton<int>(
            showSelectedIcon: false,
            style: const ButtonStyle(visualDensity: VisualDensity.compact),
            segments: [
              for (var i = 0; i < widget.videoIds.length; i++)
                ButtonSegment(value: i, label: Text('Way ${i + 1}')),
            ],
            selected: {_variant},
            onSelectionChanged: (selection) => _showVariant(selection.first),
          ),
        ],
        const SizedBox(height: 4),
        Text(
          signVideoCredit,
          textAlign: TextAlign.center,
          style: textTheme.labelSmall?.copyWith(color: colors.onSurfaceVariant),
        ),
      ],
    );
  }
}

class _Thumbnail extends StatelessWidget {
  const _Thumbnail({required this.videoId, required this.onTap});

  final String videoId;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;

    return Semantics(
      button: true,
      label: 'Watch how to sign it on YouTube',
      excludeSemantics: true,
      child: Material(
        color: colors.surfaceContainerHighest,
        child: InkWell(
          onTap: onTap,
          child: Stack(
            fit: StackFit.expand,
            children: [
              Image.network(
                'https://i.ytimg.com/vi/$videoId/hqdefault.jpg',
                fit: BoxFit.cover,
                errorBuilder: (_, _, _) => const SizedBox.shrink(),
              ),
              Center(
                child: DecoratedBox(
                  decoration: const BoxDecoration(
                    color: Color(0xCC000000),
                    shape: BoxShape.circle,
                  ),
                  child: const Padding(
                    padding: EdgeInsets.all(10),
                    child: Icon(
                      Icons.play_arrow_rounded,
                      color: Colors.white,
                      size: 32,
                    ),
                  ),
                ),
              ),
              const Positioned(
                right: 6,
                bottom: 6,
                child: Icon(
                  Icons.open_in_new_rounded,
                  color: Colors.white,
                  size: 18,
                  shadows: [Shadow(blurRadius: 6, color: Colors.black)],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The video's still frame, shown while the player loads.
class _Still extends StatelessWidget {
  const _Still({required this.videoId});

  final String videoId;

  @override
  Widget build(BuildContext context) {
    return Stack(
      fit: StackFit.expand,
      children: [
        const ColoredBox(color: Colors.black),
        Image.network(
          'https://i.ytimg.com/vi/$videoId/hqdefault.jpg',
          fit: BoxFit.cover,
          errorBuilder: (_, _, _) => const SizedBox.shrink(),
        ),
        const Center(
          child: SizedBox.square(
            dimension: 24,
            child: CircularProgressIndicator(strokeWidth: 2.5),
          ),
        ),
      ],
    );
  }
}
