package ae.n71.modl;

import org.json.JSONObject;
import java.nio.charset.StandardCharsets;

/**
 * Zero-dependency JNI bridge to Pure-Rust `libguardian_rs.so` (MODL (25M)).
 * Uses UTF-8 byte[] across JNI so English, Emirati Arabic, diacritics,
 * homoglyphs, and 4-byte emojis work safely under Android ART CheckJNI.
 */
public final class ModlNative {
    static {
        System.loadLibrary("guardian_rs");
    }

    private static native byte[] nativeAnalyzeTier0(
            byte[] textUtf8,
            byte[] senderUtf8,
            int isSavedContact
    );

    private static native byte[] nativeLoadCore(
            byte[] gslmPath,
            byte[] engramPath,
            byte[] engramMidPath,
            byte[] gtokPath
    );

    private static native byte[] nativeLoadAdapter(byte[] loraPath);

    private static native byte[] nativeSetEngramEnabled(int enabled);

    private static native byte[] nativeRun(byte[] promptUtf8, int generateMax);

    private static native byte[] nativeScoreClasses(
            byte[] promptUtf8,
            byte[] preUtf8,
            byte[] sufUtf8,
            byte[] classIdsCsvUtf8,
            int useObfPrefix
    );

    private static native byte[] nativeScoreClassesWithAdapter(
            byte[] adapterPathUtf8,
            byte[] promptUtf8,
            byte[] preUtf8,
            byte[] sufUtf8,
            byte[] classIdsCsvUtf8,
            int useObfPrefix
    );

    private static byte[] utf8(String s) {
        return (s == null ? "" : s).getBytes(StandardCharsets.UTF_8);
    }

    private static JSONObject parse(byte[] raw) {
        try {
            String s = (raw == null) ? "{\"ok\":false,\"error\":\"null JNI response\"}"
                    : new String(raw, StandardCharsets.UTF_8);
            return new JSONObject(s);
        } catch (Exception e) {
            try {
                JSONObject err = new JSONObject();
                err.put("ok", false);
                err.put("error", "JSON parse error: " + e.getMessage());
                return err;
            } catch (Exception ignored) {
                return new JSONObject();
            }
        }
    }

    public static JSONObject analyzeTier0(String text, String sender, boolean isSavedContact) {
        return parse(nativeAnalyzeTier0(utf8(text), utf8(sender), isSavedContact ? 1 : 0));
    }

    public static JSONObject loadCore(String gslmPath, String engramPath, String engramMidPath, String gtokPath) {
        return parse(nativeLoadCore(utf8(gslmPath), utf8(engramPath), utf8(engramMidPath), utf8(gtokPath)));
    }

    public static JSONObject loadAdapter(String loraPath) {
        return parse(nativeLoadAdapter(utf8(loraPath)));
    }

    public static JSONObject setEngramEnabled(boolean enabled) {
        return parse(nativeSetEngramEnabled(enabled ? 1 : 0));
    }

    public static JSONObject run(String prompt, int generateMax) {
        return parse(nativeRun(utf8(prompt), generateMax));
    }

    public static JSONObject scoreClasses(String prompt, String pre, String suf, String classIdsCsv, boolean useObfPrefix) {
        return parse(nativeScoreClasses(utf8(prompt), utf8(pre), utf8(suf), utf8(classIdsCsv), useObfPrefix ? 1 : 0));
    }

    public static JSONObject scoreClassesWithAdapter(
            String adapterPath,
            String prompt,
            String pre,
            String suf,
            String classIdsCsv,
            boolean useObfPrefix
    ) {
        return parse(nativeScoreClassesWithAdapter(
                utf8(adapterPath),
                utf8(prompt),
                utf8(pre),
                utf8(suf),
                utf8(classIdsCsv),
                useObfPrefix ? 1 : 0
        ));
    }
}
