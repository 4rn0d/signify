import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/models/sign_videos.dart';
import 'package:frontend/models/sign_words.dart';
import 'package:frontend/pages/word_practice_page.dart';
import 'package:frontend/widgets/sign_video_panel.dart';

SignWord _word(String label) =>
    signWords.firstWhere((word) => word.label == label);

void main() {
  test('every video belongs to a gloss the app knows', () {
    for (final gloss in signVideoIds.keys) {
      expect(signWordForGloss(gloss), isNotNull, reason: gloss);
    }
  });

  test('video ids look like YouTube ids', () {
    final youtubeId = RegExp(r'^[\w-]{11}$');
    for (final id in signVideoIds.values) {
      expect(id, matches(youtubeId));
    }
  });

  test('a word lists one video per way of signing it', () {
    expect(_word('Eat').videoIds, hasLength(2));
    expect(_word('Hello').videoIds, hasLength(1));
    // BED2 has no YouTube copy on ASL-LEX: only BED1's video.
    expect(_word('Bed').videoIds, [signVideoIds['BED1']]);
    expect(_word('Woman').videoIds, isEmpty);
  });

  testWidgets('without an embedded player, the video is a YouTube link', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SignVideoPanel(
            videoIds: _word('Hello').videoIds,
            embedded: false,
          ),
        ),
      ),
    );

    expect(
      find.bySemanticsLabel('Watch how to sign it on YouTube'),
      findsOneWidget,
    );
    expect(find.text(signVideoCredit), findsOneWidget);
    expect(find.text('Way 1'), findsNothing);
  });

  testWidgets('a word signed two ways can switch videos', (tester) async {
    final ids = _word('Eat').videoIds;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(body: SignVideoPanel(videoIds: ids, embedded: false)),
      ),
    );

    Image thumbnail() => tester.widget<Image>(find.byType(Image));
    expect((thumbnail().image as NetworkImage).url, contains(ids[0]));

    await tester.tap(find.text('Way 2'));
    await tester.pump();

    expect((thumbnail().image as NetworkImage).url, contains(ids[1]));
  });

  testWidgets('the practice page shows the video beside the word', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1000, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(
      MaterialApp(
        home: WordPracticePage(
          words: [_word('Hello'), _word('Woman')],
          embedVideo: false,
        ),
      ),
    );
    await tester.pump();

    final word = tester.getCenter(
      find.byKey(const ValueKey('word-practice-target')),
    );
    final video = tester.getCenter(
      find.byKey(const ValueKey('sign-video-panel')),
    );
    expect(video.dx, greaterThan(word.dx));
    expect((video.dy - word.dy).abs(), lessThan(80));

    // Woman has no video yet: the word alone.
    await tester.tap(find.text('Skip'));
    await tester.pump();
    expect(find.text('Woman'), findsOneWidget);
    expect(find.byKey(const ValueKey('sign-video-panel')), findsNothing);
  });
}
