import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:webview_windows/webview_windows.dart';

import '../models/sign_videos.dart';

/// YouTube's embedded player inside the app on Windows, in a WebView2
/// (youtube_player_iframe has no Windows support).
///
/// YouTube refuses to play an embed without a site origin ("Error 153"), so
/// the player page is served from a virtual https host mapped to a local
/// folder, instead of being loaded as a bare string.
///
/// To keep YouTube's overlay (title, buttons, end screen) off the sign, the
/// player has no controls, gets no mouse input, and loops just before the end
/// so it never reaches the "ended" state. Changing [videoId] reuses the same
/// player (no WebView2 or page reload), and [placeholder] covers it until the
/// first frame plays.
class WindowsYouTubePlayer extends StatefulWidget {
  const WindowsYouTubePlayer({
    required this.videoId,
    required this.placeholder,
    required this.fallback,
    super.key,
  });

  final String videoId;

  /// Shown while WebView2 starts and the video loads.
  final Widget placeholder;

  /// Shown when WebView2 is unavailable (runtime missing, plugin not built).
  final Widget fallback;

  @override
  State<WindowsYouTubePlayer> createState() => _WindowsYouTubePlayerState();
}

class _WindowsYouTubePlayerState extends State<WindowsYouTubePlayer> {
  /// A reserved .example name, so it can never shadow a real site.
  static const _host = 'signify-player.example';
  static Future<String>? _folder;
  static final _videoIdPattern = RegExp(r'^[\w-]{11}$');

  /// YouTube's overlay keeps a fixed size in page pixels; at 0.6 it is drawn
  /// 40% smaller while the video is scaled back up to fill the view.
  static const _zoom = 0.6;

  final _controller = WebviewController();
  StreamSubscription<dynamic>? _messages;
  bool _ready = false;
  bool _playing = false;
  bool _failed = false;

  @override
  void initState() {
    super.initState();
    unawaited(_start());
  }

  @override
  void didUpdateWidget(WindowsYouTubePlayer oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_ready && oldWidget.videoId != widget.videoId) {
      setState(() => _playing = false);
      unawaited(_switchVideo());
    }
  }

  @override
  void dispose() {
    unawaited(_messages?.cancel());
    unawaited(_controller.dispose());
    super.dispose();
  }

  Future<void> _start() async {
    try {
      final folder = await (_folder ??= _writePlayerPage());
      await _controller.initialize();
      if (!mounted) return;
      _messages = _controller.webMessage.listen((message) {
        if (mounted && '$message' == 'playing' && !_playing) {
          setState(() => _playing = true);
        }
      });
      await _controller.setBackgroundColor(Colors.black);
      await _controller.setPopupWindowPolicy(WebviewPopupWindowPolicy.deny);
      // Render the page zoomed out: the video still fills the frame, but
      // YouTube's own pause button and title are drawn smaller over the sign.
      await _controller.setZoomFactor(_zoom);
      await _controller.addVirtualHostNameMapping(
        _host,
        folder,
        WebviewHostResourceAccessKind.allow,
      );
      await _controller.loadUrl(
        'https://$_host/player.html?v=${_checked(widget.videoId)}',
      );
      if (mounted) setState(() => _ready = true);
    } on Object catch (error) {
      // PlatformException (no WebView2 runtime, plugin missing after a hot
      // restart) or a file error: fall back to the link.
      debugPrint('WindowsYouTubePlayer: $error');
      if (mounted) setState(() => _failed = true);
    }
  }

  /// Swaps the video inside the running player: far faster than a reload.
  Future<void> _switchVideo() async {
    final id = _checked(widget.videoId);
    try {
      await _controller.executeScript('loadSign("$id")');
    } on Object {
      // Page not ready yet (YouTube's script still loading): reload it.
      await _controller.loadUrl('https://$_host/player.html?v=$id');
    }
  }

  static String _checked(String id) {
    if (!_videoIdPattern.hasMatch(id)) {
      throw ArgumentError.value(id, 'videoId', 'not a YouTube id');
    }
    return id;
  }

  /// Writes the player page once per run, in a temp folder of its own.
  static Future<String> _writePlayerPage() async {
    final folder = Directory(
      '${Directory.systemTemp.path}${Platform.pathSeparator}signify_player',
    );
    await folder.create(recursive: true);
    await File(
      '${folder.path}${Platform.pathSeparator}player.html',
    ).writeAsString(_playerPage.replaceAll('__SPEED__', '$signVideoSpeed'));
    return folder.path;
  }

  @override
  Widget build(BuildContext context) {
    if (_failed) return widget.fallback;
    return Stack(
      fit: StackFit.expand,
      children: [
        const ColoredBox(color: Colors.black),
        // No hover or click reaches the player, so YouTube never shows its
        // title bar or buttons over the sign.
        if (_ready) IgnorePointer(child: Webview(_controller)),
        IgnorePointer(
          child: AnimatedOpacity(
            opacity: _playing ? 0 : 1,
            duration: const Duration(milliseconds: 200),
            child: widget.placeholder,
          ),
        ),
      ],
    );
  }
}

/// The player page, through the YouTube IFrame API: muted, no controls, slowed
/// to [signVideoSpeed], looping a moment before the end (the "ended" state
/// would bring up YouTube's end screen). Posts "playing" to Flutter once the
/// first frame shows, and exposes loadSign(id) to swap the video in place.
const _playerPage = r'''
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="referrer" content="strict-origin-when-cross-origin">
<link rel="preconnect" href="https://www.youtube-nocookie.com">
<link rel="preconnect" href="https://www.youtube.com">
<link rel="preconnect" href="https://i.ytimg.com">
<style>
  html, body { margin: 0; height: 100%; background: #000; overflow: hidden; }
  #player, iframe { border: 0; width: 100%; height: 100%; pointer-events: none; }
</style>
</head>
<body>
<div id="player"></div>
<script>
  var speed = __SPEED__;
  var id = new URLSearchParams(location.search).get('v') || '';
  var player = null;
  var pending = null;

  function post(message) {
    if (window.chrome && chrome.webview) chrome.webview.postMessage(message);
  }

  window.loadSign = function (next) {
    if (!/^[A-Za-z0-9_-]{11}$/.test(next)) return;
    if (player && player.loadVideoById) {
      player.loadVideoById(next);
    } else {
      pending = next;
    }
  };

  function onYouTubeIframeAPIReady() {
    if (!/^[A-Za-z0-9_-]{11}$/.test(id)) return;
    player = new YT.Player('player', {
      host: 'https://www.youtube-nocookie.com',
      videoId: id,
      playerVars: { autoplay: 1, mute: 1, controls: 0, disablekb: 1,
                    playsinline: 1, rel: 0, iv_load_policy: 3, fs: 0 },
      events: {
        onReady: function (e) {
          e.target.mute();
          e.target.setPlaybackRate(speed);
          if (pending) { e.target.loadVideoById(pending); pending = null; }
          else { e.target.playVideo(); }
        },
        onStateChange: function (e) {
          if (e.data === YT.PlayerState.PLAYING) {
            if (e.target.getPlaybackRate() !== speed) e.target.setPlaybackRate(speed);
            post('playing');
          } else if (e.data === YT.PlayerState.ENDED) {
            e.target.seekTo(0, true);
            e.target.playVideo();
          }
        }
      }
    });
    // Loop just before the end, so the end screen never appears.
    setInterval(function () {
      if (!player || !player.getDuration) return;
      var duration = player.getDuration();
      if (duration > 0 && player.getCurrentTime() >= duration - 0.2) {
        player.seekTo(0, true);
      }
    }, 50);
  }
</script>
<script src="https://www.youtube.com/iframe_api"></script>
</body>
</html>
''';
