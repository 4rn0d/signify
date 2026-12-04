import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/widgets/walkthrough_overlay.dart';

void main() {
  testWidgets('shows Gragas guidance and advances the tour', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(320, 800);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final targetKey = GlobalKey();
    var nextCalls = 0;
    var skipCalls = 0;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Stack(
            children: [
              Center(child: SizedBox(key: targetKey, width: 120, height: 60)),
              WalkthroughOverlay(
                step: 1,
                targetKey: targetKey,
                onNext: () => nextCalls++,
                onSkip: () => skipCalls++,
                mascotBuilder: () => const Icon(Icons.face),
              ),
            ],
          ),
        ),
      ),
    );
    await tester.pump();
    expect(tester.takeException(), isNull);

    expect(find.text('Your profile'), findsOneWidget);
    expect(find.text('Gragas  ·  Step 2 of 13'), findsOneWidget);
    expect(find.byType(CustomPaint), findsWidgets);

    await tester.tap(find.text('Back'));
    await tester.pump();
    expect(nextCalls, 1);

    await tester.tap(find.text('Skip'));
    await tester.pump();
    expect(skipCalls, 1);
  });
}
