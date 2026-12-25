package ae.n71.modl;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * MODL (25M) Hybrid 1-Token Callable Tool Router & Android Notification Helper.
 *
 * Pure neural 1-token pipeline on the untouched 2.0B Q8_0 base + Dual Flash Engram:
 *   1. `shield_5class.glora`       -> 1-token 5-class Scam Shield (cached in RAM, 0.00 ms hot-swap)
 *   2. `router_4class.glora`       -> 1-token 4-class intent (`SHIELD`, `SETTINGS`, `CHAT`, `UNSUPPORTED`)
 *   3. `android_ops_18class.glora` -> 1-token 18-class verified Android Settings Navigator
 */
public final class ModlRouter {

    public static final String CHANNEL_SHIELD_ALERTS = "modl_shield_alerts_v2";
    public static final String EXTRA_INTERCEPTED_SENDER = "intercepted_sender";
    public static final String EXTRA_INTERCEPTED_BODY = "intercepted_body";
    public static final String EXTRA_INTERCEPTED_VERDICT = "intercepted_verdict";
    public static final String EXTRA_INTERCEPTED_RISK = "intercepted_risk";
    public static final String EXTRA_INTERCEPTED_APP = "intercepted_app";
    public static final String EXTRA_INTERCEPTED_PKG = "intercepted_pkg";
    public static final String EXTRA_OPEN_TAB = "open_tab";

    public static final String SKILL_SHIELD = "shield_5class";
    public static final String SKILL_OPS = "android_ops_18class";
    public static final String SKILL_ROUTER = "router_4class";
    public static final String SKILL_CHAT = "guidance_card";
    public static final String SKILL_UNSUPPORTED = "unsupported_card";

    // Canonical 1-token orthogonal pretrained verbalizer IDs (verified in modl_25m_tokenizer.json)
    public static final String SHIELD_CLASS_IDS = "6353,8821,7648,16918,32529";
    public static final String[] SHIELD_LABELS = {
            "SAFE_PERSONAL", "TRANSACTION", "PROMO_SPAM", "PII_SUSPICIOUS", "PHISHING_SCAM"
    };

    public static final String ROUTER_CLASS_IDS = "14072,19596,1693,5623";
    public static final String[] ROUTER_LABELS = {"SHIELD", "SETTINGS", "CHAT", "UNSUPPORTED"};

    public static final String OPS18_CLASS_IDS =
            "22578,7185,2134,1056,22002,8635,23470,25291,20044,3431,6812,8957,8043,10770,5237,7460,14472,4674";

    public static final String[] OPS18_INTENTS = {
            "android.settings.ACTION_NOTIFICATION_LISTENER_SETTINGS",
            "android.settings.VPN_SETTINGS",
            "android.settings.IGNORE_BATTERY_OPTIMIZATION_SETTINGS",
            "android.settings.APPLICATION_DETAILS_SETTINGS",
            "android.settings.MANAGE_DEFAULT_APPS_SETTINGS",
            "android.settings.SECURITY_SETTINGS",
            "android.settings.PRIVACY_SETTINGS",
            "android.settings.APP_NOTIFICATION_SETTINGS",
            "android.settings.BATTERY_SAVER_SETTINGS",
            "android.settings.ACCESSIBILITY_SETTINGS",
            "android.settings.WIFI_SETTINGS",
            "android.settings.BLUETOOTH_SETTINGS",
            "android.settings.DISPLAY_SETTINGS",
            "android.settings.INTERNAL_STORAGE_SETTINGS",
            "android.settings.SOUND_SETTINGS",
            "android.settings.LOCATION_SOURCE_SETTINGS",
            "android.settings.AIRPLANE_MODE_SETTINGS",
            "android.settings.LOCALE_SETTINGS"
    };

    public static final String[] OPS18_FRIENDLY_EN = {
            "Notification Access",
            "VPN Settings",
            "Battery Optimization",
            "App Info & Permissions",
            "Default Apps",
            "Security & Play Protect",
            "Privacy Settings",
            "App Notifications",
            "Battery Saver",
            "Accessibility",
            "Wi-Fi Settings",
            "Bluetooth Settings",
            "Display & Brightness",
            "Storage Settings",
            "Sound & Volume",
            "Location & GPS",
            "Airplane Mode",
            "System Language"
    };

    public static final String[] OPS18_FRIENDLY_AR = {
            "الوصول إلى الإشعارات",
            "إعدادات VPN",
            "تحسين البطارية",
            "معلومات التطبيق والأذونات",
            "التطبيقات الافتراضية",
            "الأمان والحماية",
            "إعدادات الخصوصية",
            "إشعارات التطبيق",
            "توفير البطارية",
            "تسهيلات الاستخدام",
            "إعدادات الواي فاي",
            "إعدادات البلوتوث",
            "الشاشة والسطوع",
            "إعدادات التخزين",
            "الصوت ومستوى الصوت",
            "الموقع و GPS",
            "وضع الطيران",
            "لغة الجهاز"
    };

    public static String friendlySettingName(int classIdx, boolean arabic) {
        String[] list = arabic ? OPS18_FRIENDLY_AR : OPS18_FRIENDLY_EN;
        if (classIdx >= 0 && classIdx < list.length) return list[classIdx];
        return arabic ? "إعدادات الهاتف" : "Phone Settings";
    }

    private static final Pattern ARABIC_PAT = Pattern.compile("[\\u0600-\\u06FF]");

    public static final class RouteDecision {
        public String adapterKey;
        public String routeLabel;
        public String displaySkill;
        public double confidence;
        public double routerMs;
    }

    public static final class ShieldOutcome {
        public boolean ok;
        public String error;
        public String verdict;
        public double riskProb;
        public double topClassProb;
        public double probSafe;
        public double probTxn;
        public double probPromo;
        public double probSusp;
        public double probPhish;
        public double latencyMs;
        public double weightRamMb;
        public double rssMb;
        public double peakRssMb;
        public long engramBytesRead;
        public JSONObject raw;
    }

    public static final class OpsOutcome {
        public boolean ok;
        public String error;
        public int classIdx;
        public String intentAction;
        public String friendlyName;
        public double confidence;
        public double latencyMs;
        public double weightRamMb;
        public double rssMb;
        public double peakRssMb;
        public long engramBytesRead;
        public JSONObject raw;
    }

    public static boolean isArabic(String s) {
        return s != null && ARABIC_PAT.matcher(s).find();
    }

    /**
     * Calibrate 5-class neural probabilities cleanly so background alerts, manual checks,
     * and the Monitor feed never disagree:
     *   - riskProb >= 0.85 -> PHISHING_SCAM (high alert / sweep)
     *   - riskProb >= 0.50 -> PII_SUSPICIOUS (caution warning)
     *   - riskProb <  0.50 -> highest benign class (SAFE_PERSONAL / TRANSACTION / PROMO_SPAM)
     */
    public static String calibrateVerdict(ShieldOutcome res) {
        if (res == null) return "SAFE_PERSONAL";
        if (res.riskProb >= 0.85) return "PHISHING_SCAM";
        if (res.riskProb >= 0.50) return "PII_SUSPICIOUS";
        if (res.probTxn >= res.probSafe && res.probTxn >= res.probPromo) return "TRANSACTION";
        if (res.probPromo >= res.probSafe && res.probPromo >= res.probTxn) return "PROMO_SPAM";
        return "SAFE_PERSONAL";
    }

    public static double calibratedConfidencePct(ShieldOutcome res, String calibratedVerdict) {
        if (res == null) return 0.0;
        if ("PHISHING_SCAM".equals(calibratedVerdict) || "PII_SUSPICIOUS".equals(calibratedVerdict)) {
            return res.riskProb * 100.0;
        }
        if ("TRANSACTION".equals(calibratedVerdict)) return res.probTxn * 100.0;
        if ("PROMO_SPAM".equals(calibratedVerdict)) return res.probPromo * 100.0;
        return res.probSafe * 100.0;
    }

    private static String safeTruncate(String s, int maxChars) {
        if (s == null || s.length() <= maxChars) return s == null ? "" : s;
        int end = maxChars;
        if (end > 0 && Character.isHighSurrogate(s.charAt(end - 1))) {
            end--;
        }
        return s.substring(0, end) + "...";
    }

    public static String humanVerdict(String verdict) {
        if (verdict == null) return "Safe Message";
        if (verdict.contains("PHISH")) return "Likely Scam / Phishing";
        if (verdict.contains("SUSP") || verdict.contains("PII")) return "Suspicious — Verify First";
        if (verdict.contains("PROMO")) return "Promotional Message";
        if (verdict.contains("TRANS")) return "Legitimate Transaction / OTP";
        return "Safe Message";
    }

    /**
     * Pure 1-token neural routing (`router_4class.glora`, ~49-74 ms, 0 MB KV cache).
     */
    public static RouteDecision decideSkill(
            File modelDir,
            String userText,
            boolean shieldEnabled,
            boolean opsEnabled,
            boolean chatEnabled,
            boolean useNeuralRouter
    ) {
        RouteDecision out = new RouteDecision();
        out.routeLabel = "SHIELD";
        out.confidence = 1.0;
        out.routerMs = 0.0;

        String clean = userText == null ? "" : userText.trim();
        File routerFile = new File(modelDir, SKILL_ROUTER + ".glora");
        if (useNeuralRouter && routerFile.exists()) {
            JSONObject r = ModlNative.scoreClassesWithAdapter(
                    routerFile.getAbsolutePath(), clean, "Route:\n", "\nTool:", ROUTER_CLASS_IDS, false);
            if (r.optBoolean("ok", false)) {
                int idx = r.optInt("best_idx", 0);
                if (idx < 0 || idx >= ROUTER_LABELS.length) idx = 0;
                out.routeLabel = ROUTER_LABELS[idx];
                out.routerMs = r.optDouble("latency_ms", 0.0);
                JSONArray probs = r.optJSONArray("probs");
                if (probs != null && idx < probs.length()) {
                    out.confidence = probs.optDouble(idx, 0.0);
                }
            }
        }

        if ("SETTINGS".equals(out.routeLabel) && opsEnabled) {
            out.adapterKey = SKILL_OPS;
            out.displaySkill = "Device Settings";
        } else if ("SHIELD".equals(out.routeLabel) && shieldEnabled) {
            out.adapterKey = SKILL_SHIELD;
            out.displaySkill = "Scam Protection";
        } else if ("UNSUPPORTED".equals(out.routeLabel)) {
            out.adapterKey = SKILL_UNSUPPORTED;
            out.displaySkill = "MODL Offline Scope";
        } else if ("CHAT".equals(out.routeLabel) && chatEnabled) {
            out.adapterKey = SKILL_CHAT;
            out.displaySkill = "Safety Guidance";
        } else if (shieldEnabled) {
            out.adapterKey = SKILL_SHIELD;
            out.displaySkill = "Scam Protection";
        } else if (opsEnabled) {
            out.adapterKey = SKILL_OPS;
            out.displaySkill = "Device Settings";
        } else {
            out.adapterKey = SKILL_CHAT;
            out.displaySkill = "Safety Guidance";
        }
        return out;
    }

    /**
     * Run native 5-class Scam Shield via balanced FP16 `shield_5class.glora`
     * atomically mounted on top of the untouched 2.0B Q8_0 base (`0.00 ms` warm swap).
     */
    public static ShieldOutcome runNativeShield(File modelDir, String messageBody) {
        ShieldOutcome out = new ShieldOutcome();
        File shieldFile = new File(modelDir, SKILL_SHIELD + ".glora");
        if (!shieldFile.exists() || shieldFile.length() <= 0) {
            out.ok = false;
            out.error = "Missing adapter: " + shieldFile.getName();
            return out;
        }
        JSONObject r = ModlNative.scoreClassesWithAdapter(
                shieldFile.getAbsolutePath(), messageBody, "Message:\n", "\nVerdict:", SHIELD_CLASS_IDS, true);
        out.raw = r;
        out.ok = r.optBoolean("ok", false);
        out.error = r.optString("error", "");
        if (!out.ok) return out;

        int idx = r.optInt("best_idx", 0);
        if (idx < 0 || idx >= SHIELD_LABELS.length) idx = 0;
        out.verdict = SHIELD_LABELS[idx];
        JSONArray probs = r.optJSONArray("probs");
        if (probs != null && probs.length() >= 5) {
            out.probSafe = probs.optDouble(0, 0.0);
            out.probTxn = probs.optDouble(1, 0.0);
            out.probPromo = probs.optDouble(2, 0.0);
            out.probSusp = probs.optDouble(3, 0.0);
            out.probPhish = probs.optDouble(4, 0.0);
            out.topClassProb = probs.optDouble(idx, 0.0);
        }
        out.riskProb = out.probSusp + out.probPhish;
        out.latencyMs = r.optDouble("latency_ms", 0.0);
        out.weightRamMb = r.optDouble("weight_ram_mb", 29.5);
        out.rssMb = r.optDouble("rss_mb", 0.0);
        out.peakRssMb = r.optDouble("peak_rss_mb", 0.0);
        out.engramBytesRead = r.optLong("engram_bytes_read", 0);
        return out;
    }

    /**
     * Run 1-token 18-class Android 14 Settings Navigator (`android_ops_18class.glora`)
     * atomically via cached FP16 adapter selection.
     */
    public static OpsOutcome runAndroidOps18(File modelDir, String userRequest) {
        OpsOutcome out = new OpsOutcome();
        File opsFile = new File(modelDir, SKILL_OPS + ".glora");
        JSONObject r = ModlNative.scoreClassesWithAdapter(
                opsFile.getAbsolutePath(), userRequest, "Setting:\n", "\nTarget:", OPS18_CLASS_IDS, false);
        out.raw = r;
        out.ok = r.optBoolean("ok", false);
        out.error = r.optString("error", "");
        if (!out.ok) return out;

        int idx = r.optInt("best_idx", 0);
        if (idx < 0 || idx >= OPS18_INTENTS.length) idx = 0;
        out.classIdx = idx;
        out.intentAction = OPS18_INTENTS[idx];
        out.friendlyName = OPS18_FRIENDLY_EN[idx];
        JSONArray probs = r.optJSONArray("probs");
        if (probs != null && idx < probs.length()) {
            out.confidence = probs.optDouble(idx, 0.0);
        }
        out.latencyMs = r.optDouble("latency_ms", 0.0);
        out.weightRamMb = r.optDouble("weight_ram_mb", 14.0);
        out.rssMb = r.optDouble("rss_mb", 0.0);
        out.peakRssMb = r.optDouble("peak_rss_mb", 0.0);
        out.engramBytesRead = r.optLong("engram_bytes_read", 0);
        return out;
    }

    public static Intent buildVerifiedSettingsIntent(Context ctx, String action) {
        if (action == null || action.isEmpty()) return null;
        Intent intent = new Intent(action);
        if ("android.settings.APPLICATION_DETAILS_SETTINGS".equals(action)) {
            intent.setData(Uri.fromParts("package", ctx.getPackageName(), null));
        } else if ("android.settings.APP_NOTIFICATION_SETTINGS".equals(action)) {
            intent.putExtra("android.provider.extra.APP_PACKAGE", ctx.getPackageName());
        } else if ("android.settings.IGNORE_BATTERY_OPTIMIZATION_SETTINGS".equals(action)
                && ctx.getPackageManager().resolveActivity(intent, 0) == null) {
            intent = new Intent("android.settings.BATTERY_SAVER_SETTINGS");
        }
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        if (ctx.getPackageManager().resolveActivity(intent, 0) != null) {
            return intent;
        }
        // Fallback to general settings only if OEM hides specific activity
        Intent fallback = new Intent("android.settings.SETTINGS");
        fallback.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        return fallback;
    }

    public static String deterministicGuidanceReply(String userText, boolean unsupported) {
        boolean ar = isArabic(userText);
        if (unsupported) {
            return ar
                    ? "تطبيق MODL هو نموذج تجريبي يوضح بنية MODL على جهازك، وليس تطبيق محادثة عامة. يعمل دون إنترنت لفحص الرسائل المشبوهة وفتح إعدادات الهاتف فقط."
                    : "MODL is a lightweight proof-of-concept of the MODL architecture, not a full AI chat. It runs offline only to check suspicious messages and open phone settings.";
        }
        String low = userText == null ? "" : userText.toLowerCase(Locale.US);
        if (low.contains("clicked") || low.contains("card") || low.contains("entered") || low.contains("دخلت") || low.contains("بطاقت")) {
            return ar
                    ? "إذا ضغطت على رابط مشبوه أو أدخلت بيانات بطاقتك:\n1. أوقف البطاقة فوراً من تطبيق البنك الرسمي.\n2. لا تشارك أي رمز تحقق مع أي متصل.\n3. غيّر كلمة مرور الحساب وتواصل مع البنك."
                    : "If you tapped a suspicious link or entered card details:\n1. Freeze your card immediately in your official bank app.\n2. Never share any verification code with callers.\n3. Change your password and contact your bank.";
        }
        return ar
                ? "MODL هو نموذج تجريبي خفيف يوضح بنية MODL، وليس تطبيق محادثة عامة. يمكنك لصق أي رسالة أو رابط مشبوه لفحصه دون إنترنت، أو طلب فتح إعداد في هاتفك (مثل الواي فاي، السطوع، البطارية، أو الخصوصية)."
                : "MODL is a proof-of-concept of the MODL architecture — not a full AI chat assistant. Paste any suspicious SMS or WhatsApp message to check it offline, or ask to open a phone setting (like Wi-Fi, brightness, battery, or privacy).";
    }

    public static void ensureNotificationChannel(Context ctx) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm == null) return;
            NotificationChannel ch = new NotificationChannel(
                    CHANNEL_SHIELD_ALERTS,
                    "MODL Scam Warnings",
                    NotificationManager.IMPORTANCE_HIGH
            );
            ch.setDescription("Offline scam and suspicious message warnings from MODL");
            ch.enableVibration(true);
            ch.setVibrationPattern(new long[]{0, 220, 100, 220});
            ch.setLockscreenVisibility(Notification.VISIBILITY_PUBLIC);
            ch.setBypassDnd(false);
            nm.createNotificationChannel(ch);
        }
    }

    public static void postShieldNotification(
            Context ctx,
            int notifId,
            String sender,
            String messageBody,
            String verdict,
            double riskPct
    ) {
        postShieldNotification(ctx, notifId, sender, messageBody, verdict, riskPct, false);
    }

    public static void postShieldNotification(
            Context ctx,
            int notifId,
            String sender,
            String messageBody,
            String verdict,
            double riskPct,
            boolean bannerIntercepted
    ) {
        postShieldNotification(ctx, notifId, sender, messageBody, verdict, riskPct, bannerIntercepted, "", "");
    }

    public static void postShieldNotification(
            Context ctx,
            int notifId,
            String sender,
            String messageBody,
            String verdict,
            double riskPct,
            boolean bannerIntercepted,
            String sourceAppName,
            String sourcePkg
    ) {
        ensureNotificationChannel(ctx);
        NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm == null) return;

        boolean highRisk = verdict.contains("PHISH") || verdict.contains("SUSP") || verdict.contains("PII");
        boolean hasSender = sender != null && !sender.trim().isEmpty();
        boolean hasApp = sourceAppName != null && !sourceAppName.trim().isEmpty();
        String originSuffix;
        if (hasSender && hasApp) {
            originSuffix = sender.trim() + " - " + sourceAppName.trim();
        } else if (hasSender) {
            originSuffix = sender.trim();
        } else if (hasApp) {
            originSuffix = sourceAppName.trim();
        } else {
            originSuffix = "Unknown";
        }
        String title;
        if (verdict.contains("PHISH")) {
            title = (bannerIntercepted ? "MODL Hidden Scam Alert \u00B7 " : "MODL Scam Warning \u00B7 ") + originSuffix;
        } else if (verdict.contains("SUSP") || verdict.contains("PII")) {
            title = "MODL Verify Carefully \u00B7 " + originSuffix;
        } else if (verdict.contains("PROMO")) {
            title = "MODL Promotional Message \u00B7 " + originSuffix;
        } else if (verdict.contains("TRANS")) {
            title = "MODL Bank Alert \u00B7 " + originSuffix;
        } else {
            title = "MODL Safe Message \u00B7 " + originSuffix;
        }

        String preview = safeTruncate(messageBody, 107);
        String summary;
        if (verdict.contains("PHISH")) {
            String prefix = bannerIntercepted
                    ? "Suspicious alert hidden \u2014 do not tap links or share codes: "
                    : "Looks like a scam \u2014 do not tap links or share codes: ";
            summary = prefix + preview;
        } else if (verdict.contains("SUSP") || verdict.contains("PII")) {
            summary = "Unusual message \u2014 confirm with the sender first: " + preview;
        } else {
            summary = humanVerdict(verdict) + " \u2014 " + preview;
        }

        Intent tapIntent = new Intent(ctx, MainActivity.class);
        tapIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        tapIntent.putExtra(EXTRA_INTERCEPTED_SENDER, sender);
        tapIntent.putExtra(EXTRA_INTERCEPTED_BODY, messageBody);
        tapIntent.putExtra(EXTRA_INTERCEPTED_VERDICT, verdict);
        tapIntent.putExtra(EXTRA_INTERCEPTED_RISK, riskPct);
        tapIntent.putExtra(EXTRA_INTERCEPTED_APP, sourceAppName == null ? "" : sourceAppName);
        tapIntent.putExtra(EXTRA_INTERCEPTED_PKG, sourcePkg == null ? "" : sourcePkg);
        tapIntent.putExtra(EXTRA_OPEN_TAB, "monitor");

        int flags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            flags |= PendingIntent.FLAG_IMMUTABLE;
        }
        PendingIntent pi = PendingIntent.getActivity(ctx, notifId, tapIntent, flags);

        Notification.Builder nb = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                ? new Notification.Builder(ctx, CHANNEL_SHIELD_ALERTS)
                : new Notification.Builder(ctx);
        nb.setSmallIcon(R.drawable.ic_notif_modl)
                .setContentTitle(title)
                .setContentText(summary)
                .setStyle(new Notification.BigTextStyle().bigText(summary))
                .setAutoCancel(true)
                .setContentIntent(pi)
                .setOnlyAlertOnce(false)
                .setVisibility(Notification.VISIBILITY_PUBLIC)
                .setGroup("modl_alert_" + notifId)
                .setCategory(highRisk ? Notification.CATEGORY_ALARM : Notification.CATEGORY_MESSAGE);

        if (verdict.contains("PHISH")) {
            nb.addAction(new Notification.Action.Builder(null, "Inspect Safely in MODL", pi).build());
        }
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
            nb.setPriority(Notification.PRIORITY_MAX);
            nb.setDefaults(Notification.DEFAULT_ALL);
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
            nb.setColor(verdict.contains("PHISH") ? 0xFFEF4444 : (highRisk ? 0xFFF59E0B : 0xFF22C55E));
        }
        nm.notify(notifId, nb.build());
    }
}
