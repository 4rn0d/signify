import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/pages/profile_page.dart';
import 'package:frontend/services/user_profile_service.dart';
import 'package:frontend/theme/app_theme.dart';

void main() {
  testWidgets('preview', (tester) async {
    tester.view.physicalSize = const Size(1200, 800);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final key = GlobalKey();
    await tester.pumpWidget(RepaintBoundary(
      key: key,
      child: MaterialApp(
        theme: AppTheme.light,
        home: ProfilePage(
          email: 'person@example.com',
          profile: Future.value(const UserProfile(displayName: 'Player One', exp: 420)),
        ),
      ),
    ));
    await tester.pumpAndSettle();
    await tester.runAsync(() async {
      final b = key.currentContext!.findRenderObject()! as RenderRepaintBoundary;
      final image = await b.toImage(pixelRatio: 1);
      final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
      File('C:/Users/arnau/AppData/Local/Temp/claude/9e04637735a08eaf/ec557f24-959f-43d4-8479-4a15de2f2475/scratchpad/' + 'profile.png').writeAsBytesSync(bytes!.buffer.asUint8List());
    });
  });
}
