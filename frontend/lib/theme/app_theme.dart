import 'package:flutter/material.dart';

abstract final class TavernPalette {
  static const wood = Color(0xFF5C3825);
  static const woodLight = Color(0xFF805236);
  static const brass = Color(0xFFAA762E);
  static const parchment = Color(0xFFF2E5C9);
  static const parchmentLight = Color(0xFFFAF2E2);
  static const canvas = Color(0xFFE6D4B0);
  static const ink = Color(0xFF2E2118);
  static const sage = Color(0xFF596344);

  // Tiles and secondary text: darker than the parchment so they stand out.
  static const tile = Color(0xFFDCC49A);
  static const tileBorder = Color(0x99805236); // woodLight, 60%
  static const mutedInk = Color(0xFF5A4636);

  // Purple potion used by progress fills.
  static const potion = Color(0xFF8A3FC4);
  static const potionLight = Color(0xFFC9A0EE);
  static const potionDark = Color(0xFF5E2590);
  static const potionTrack = Color(0xFF4D4439);
}

abstract final class AppTheme {
  static ThemeData get light {
    final colors =
        ColorScheme.fromSeed(
          seedColor: TavernPalette.wood,
          surface: TavernPalette.parchment,
          brightness: Brightness.light,
        ).copyWith(
          primary: TavernPalette.wood,
          onPrimary: TavernPalette.parchmentLight,
          secondary: TavernPalette.brass,
          onSecondary: TavernPalette.ink,
          tertiary: TavernPalette.sage,
          onTertiary: TavernPalette.parchmentLight,
          surface: TavernPalette.parchment,
          onSurface: TavernPalette.ink,
          outline: TavernPalette.woodLight,
          outlineVariant: TavernPalette.tileBorder,
          // Highlights (e.g. "you" on the leaderboard): dark wood, light text.
          primaryContainer: TavernPalette.wood,
          onPrimaryContainer: TavernPalette.parchmentLight,
          onSurfaceVariant: TavernPalette.mutedInk,
          surfaceContainerHighest: TavernPalette.tile,
          surfaceContainerHigh: TavernPalette.tile,
          error: const Color(0xFF8C3028),
        );

    return ThemeData(
      useMaterial3: true,
      colorScheme: colors,
      fontFamily: 'serif',
      scaffoldBackgroundColor: TavernPalette.canvas,
      appBarTheme: const AppBarTheme(
        backgroundColor: TavernPalette.canvas,
        foregroundColor: TavernPalette.ink,
        elevation: 0,
        scrolledUnderElevation: 0,
      ),
      cardTheme: CardThemeData(
        color: TavernPalette.parchment,
        surfaceTintColor: Colors.transparent,
        elevation: 4,
        shadowColor: TavernPalette.wood.withValues(alpha: 0.45),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: const BorderSide(color: TavernPalette.woodLight, width: 2),
        ),
      ),
      chipTheme: const ChipThemeData(
        backgroundColor: TavernPalette.wood,
        side: BorderSide(color: TavernPalette.brass),
        iconTheme: IconThemeData(color: TavernPalette.brass),
        labelStyle: TextStyle(
          color: TavernPalette.parchmentLight,
          fontWeight: FontWeight.bold,
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: TavernPalette.wood,
          foregroundColor: TavernPalette.parchmentLight,
          minimumSize: const Size(0, 48),
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
            side: const BorderSide(color: TavernPalette.woodLight),
          ),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: TavernPalette.parchmentLight,
        labelStyle: const TextStyle(color: TavernPalette.wood),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: TavernPalette.woodLight),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: BorderSide(
            color: TavernPalette.wood.withValues(alpha: 0.45),
          ),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: TavernPalette.brass, width: 2),
        ),
      ),
      progressIndicatorTheme: const ProgressIndicatorThemeData(
        color: TavernPalette.potion,
        linearTrackColor: TavernPalette.potionTrack,
      ),
      snackBarTheme: const SnackBarThemeData(
        backgroundColor: TavernPalette.wood,
        contentTextStyle: TextStyle(color: TavernPalette.parchmentLight),
        behavior: SnackBarBehavior.floating,
      ),
    );
  }
}
