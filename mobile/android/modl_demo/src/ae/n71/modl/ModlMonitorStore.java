package ae.n71.modl;

import android.app.Notification;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.RandomAccessFile;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Cross-process-safe persistent message monitoring log shared between
 * `ModlNotificationListener` (`:shield`) and `MainActivity` (UI).
 *
 * Uses OS advisory file locking (`FileChannel.lock()`) over an append-only
 * UTF-8 JSONL log file so reads/writes across separate Android OS processes
 * are never stale (unlike `SharedPreferences`) and never interleave partial lines.
 */
public final class ModlMonitorStore {

    public static final String ACTION_MONITOR_UPDATED = "ae.n71.modl.ACTION_MONITOR_UPDATED";

    private static final String LOG_FILE = "modl_monitor_events.jsonl";
    private static final String LOCK_FILE = "modl_monitor.lock";
    private static final int MAX_STORED_EVENTS = 200;
    private static final int COMPACT_THRESHOLD = 250;
    private static final int MAX_BODY_CHARS = 1200;

    private static final Object PROCESS_LOCK = new Object();

    private static final Map<String, String> KNOWN_APP_NAMES = new HashMap<>();
    private static final Map<String, String> KNOWN_ORIGIN_TYPES = new HashMap<>();

    static {
        KNOWN_APP_NAMES.put("com.google.android.apps.messaging", "Messages");
        KNOWN_APP_NAMES.put("com.android.messaging", "Messages");
        KNOWN_APP_NAMES.put("com.android.mms", "Messages");
        KNOWN_APP_NAMES.put("com.samsung.android.messaging", "Samsung Messages");
        KNOWN_APP_NAMES.put("com.whatsapp", "WhatsApp");
        KNOWN_APP_NAMES.put("com.whatsapp.w4b", "WhatsApp Business");
        KNOWN_APP_NAMES.put("org.telegram.messenger", "Telegram");
        KNOWN_APP_NAMES.put("org.telegram.messenger.web", "Telegram");
        KNOWN_APP_NAMES.put("com.facebook.orca", "Messenger");
        KNOWN_APP_NAMES.put("com.instagram.android", "Instagram");
        KNOWN_APP_NAMES.put("com.snapchat.android", "Snapchat");
        KNOWN_APP_NAMES.put("com.google.android.gm", "Gmail");
        KNOWN_APP_NAMES.put("com.microsoft.office.outlook", "Outlook");
        KNOWN_APP_NAMES.put("com.viber.voip", "Viber");
        KNOWN_APP_NAMES.put("org.thoughtcrime.securesms", "Signal");
        KNOWN_APP_NAMES.put("com.discord", "Discord");
        KNOWN_APP_NAMES.put("com.Slack", "Slack");
        KNOWN_APP_NAMES.put("com.microsoft.teams", "Teams");
        KNOWN_APP_NAMES.put("com.twitter.android", "X");
        KNOWN_APP_NAMES.put("ae.n71.modl", "MODL");

        KNOWN_ORIGIN_TYPES.put("com.google.android.apps.messaging", "SMS / RCS");
        KNOWN_ORIGIN_TYPES.put("com.android.messaging", "SMS / MMS");
        KNOWN_ORIGIN_TYPES.put("com.android.mms", "SMS / MMS");
        KNOWN_ORIGIN_TYPES.put("com.samsung.android.messaging", "SMS / RCS");
        KNOWN_ORIGIN_TYPES.put("com.whatsapp", "Chat App");
        KNOWN_ORIGIN_TYPES.put("com.whatsapp.w4b", "Business Chat");
        KNOWN_ORIGIN_TYPES.put("org.telegram.messenger", "Chat App");
        KNOWN_ORIGIN_TYPES.put("org.telegram.messenger.web", "Chat App");
        KNOWN_ORIGIN_TYPES.put("com.facebook.orca", "Chat App");
        KNOWN_ORIGIN_TYPES.put("com.instagram.android", "Social DM");
        KNOWN_ORIGIN_TYPES.put("com.snapchat.android", "Social DM");
        KNOWN_ORIGIN_TYPES.put("com.google.android.gm", "Email");
        KNOWN_ORIGIN_TYPES.put("com.microsoft.office.outlook", "Email");
        KNOWN_ORIGIN_TYPES.put("com.viber.voip", "Chat App");
        KNOWN_ORIGIN_TYPES.put("org.thoughtcrime.securesms", "Chat App");
        KNOWN_ORIGIN_TYPES.put("com.discord", "Chat App");
        KNOWN_ORIGIN_TYPES.put("com.Slack", "Work Chat");
        KNOWN_ORIGIN_TYPES.put("com.microsoft.teams", "Work Chat");
        KNOWN_ORIGIN_TYPES.put("ae.n71.modl", "Manual Check");
    }

    private ModlMonitorStore() {}

    public static final class MonitorEvent {
        public long timestampMs;
        public String sourceType;     // "notification" or "manual"
        public String appName;        // e.g. "Messages", "WhatsApp", "MODL"
        public String packageName;    // e.g. "com.google.android.apps.messaging"
        public String originType;     // e.g. "SMS / RCS", "Chat App", "Email", "Manual Check"
        public String channelId;      // Android notification channel ID if available
        public String category;       // Android Notification.category if available
        public String sender;         // Contact name, number, or conversation title
        public String body;           // Message text scanned
        public String verdict;        // SAFE_PERSONAL, TRANSACTION, PROMO_SPAM, PII_SUSPICIOUS, PHISHING_SCAM
        public double riskPct;        // Threat probability 0..100
        public double confidencePct;  // Winning class confidence 0..100
        public String engineTier;     // "Tier-0 Fast Guard" or "Rust Q8_0 Neural"
        public String actionTaken;    // "swept", "alerted", "warned", "allowed", "manual"
        public boolean swept;         // True if original scam banner was hidden
        public double latencyMs;      // Scan time in ms
        public List<String> reasons = new ArrayList<>();

        public boolean isThreat() {
            return verdict != null && (verdict.contains("PHISH") || verdict.contains("SUSP") || verdict.contains("PII"));
        }

        public JSONObject toJson() {
            JSONObject obj = new JSONObject();
            try {
                obj.put("ts", timestampMs);
                obj.put("src", nonNull(sourceType));
                obj.put("app", nonNull(appName));
                obj.put("pkg", nonNull(packageName));
                obj.put("origin", nonNull(originType));
                obj.put("ch", nonNull(channelId));
                obj.put("cat", nonNull(category));
                obj.put("sender", nonNull(sender));
                obj.put("body", truncate(nonNull(body), MAX_BODY_CHARS));
                obj.put("verdict", nonNull(verdict));
                obj.put("risk_pct", Math.round(riskPct * 10.0) / 10.0);
                obj.put("conf_pct", Math.round(confidencePct * 10.0) / 10.0);
                obj.put("tier", nonNull(engineTier));
                obj.put("action", nonNull(actionTaken));
                obj.put("swept", swept);
                obj.put("ms", Math.round(latencyMs * 100.0) / 100.0);
                JSONArray arr = new JSONArray();
                if (reasons != null) {
                    for (String r : reasons) {
                        if (r != null && !r.trim().isEmpty()) {
                            arr.put(r.trim());
                        }
                    }
                }
                obj.put("reasons", arr);
            } catch (Exception ignored) {
            }
            return obj;
        }

        public static MonitorEvent fromJson(JSONObject obj) {
            if (obj == null) return null;
            MonitorEvent e = new MonitorEvent();
            e.timestampMs = obj.optLong("ts", 0L);
            e.sourceType = obj.optString("src", "notification");
            e.appName = obj.optString("app", "");
            e.packageName = obj.optString("pkg", "");
            e.originType = obj.optString("origin", "");
            e.channelId = obj.optString("ch", "");
            e.category = obj.optString("cat", "");
            e.sender = obj.optString("sender", "");
            e.body = obj.optString("body", "");
            e.verdict = obj.optString("verdict", "SAFE_PERSONAL");
            e.riskPct = obj.optDouble("risk_pct", 0.0);
            e.confidencePct = obj.optDouble("conf_pct", 0.0);
            e.engineTier = obj.optString("tier", "");
            e.actionTaken = obj.optString("action", "allowed");
            e.swept = obj.optBoolean("swept", false);
            e.latencyMs = obj.optDouble("ms", 0.0);
            JSONArray arr = obj.optJSONArray("reasons");
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    String s = arr.optString(i, "").trim();
                    if (!s.isEmpty()) e.reasons.add(s);
                }
            }
            return e;
        }
    }

    public static String resolveAppName(Context ctx, String packageName) {
        if (packageName == null || packageName.trim().isEmpty()) {
            return "Unknown App";
        }
        String pkg = packageName.trim();
        String known = KNOWN_APP_NAMES.get(pkg);
        try {
            PackageManager pm = ctx.getPackageManager();
            ApplicationInfo ai = pm.getApplicationInfo(pkg, 0);
            CharSequence label = pm.getApplicationLabel(ai);
            if (label != null) {
                String clean = label.toString().trim();
                if (!clean.isEmpty() && !clean.equals(pkg)) {
                    return clean;
                }
            }
        } catch (Exception ignored) {
        }
        if (known != null) return known;
        int dot = pkg.lastIndexOf('.');
        if (dot >= 0 && dot + 1 < pkg.length()) {
            String tail = pkg.substring(dot + 1);
            return tail.substring(0, 1).toUpperCase(Locale.US) + tail.substring(1);
        }
        return pkg;
    }

    public static String resolveOriginType(String packageName, String notifCategory, String sourceType) {
        if ("manual".equals(sourceType)) {
            return "Manual Check";
        }
        if (packageName != null) {
            String known = KNOWN_ORIGIN_TYPES.get(packageName.trim());
            if (known != null) return known;
            String low = packageName.toLowerCase(Locale.US);
            if (low.contains("sms") || low.contains("mms") || low.contains("messaging")) {
                return "SMS / Messaging";
            }
            if (low.contains("mail")) {
                return "Email";
            }
        }
        if (notifCategory != null) {
            if (Notification.CATEGORY_MESSAGE.equals(notifCategory)) return "Messaging";
            if (Notification.CATEGORY_EMAIL.equals(notifCategory)) return "Email";
            if (Notification.CATEGORY_SOCIAL.equals(notifCategory)) return "Social";
            if (Notification.CATEGORY_PROMO.equals(notifCategory)) return "Promo";
            if (Notification.CATEGORY_CALL.equals(notifCategory)) return "Call Alert";
        }
        return "App Notification";
    }

    public static void appendEvent(Context ctx, MonitorEvent event) {
        if (ctx == null || event == null) return;
        File dir = ctx.getFilesDir();
        if (!dir.exists()) dir.mkdirs();
        File logFile = new File(dir, LOG_FILE);
        File lockFile = new File(dir, LOCK_FILE);

        synchronized (PROCESS_LOCK) {
            try (RandomAccessFile raf = new RandomAccessFile(lockFile, "rw");
                 FileChannel ch = raf.getChannel();
                 FileLock ignored = ch.lock()) {

                String line = event.toJson().toString() + "\n";
                try (FileOutputStream out = new FileOutputStream(logFile, true)) {
                    out.write(line.getBytes(StandardCharsets.UTF_8));
                    out.getFD().sync();
                }

                compactIfNeededLocked(logFile);
            } catch (Exception ignored) {
                return;
            }
        }
        notifyListeners(ctx);
    }

    public static List<MonitorEvent> loadEvents(Context ctx) {
        List<MonitorEvent> out = new ArrayList<>();
        if (ctx == null) return out;
        File dir = ctx.getFilesDir();
        if (!dir.exists()) return out;
        File logFile = new File(dir, LOG_FILE);
        File lockFile = new File(dir, LOCK_FILE);

        synchronized (PROCESS_LOCK) {
            try (RandomAccessFile raf = new RandomAccessFile(lockFile, "rw");
                 FileChannel ch = raf.getChannel();
                 FileLock ignored = ch.lock(0L, Long.MAX_VALUE, true)) {

                if (!logFile.exists() || logFile.length() == 0) return out;
                try (BufferedReader br = new BufferedReader(
                        new InputStreamReader(new FileInputStream(logFile), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        String trimmed = line.trim();
                        if (trimmed.isEmpty()) continue;
                        try {
                            MonitorEvent ev = MonitorEvent.fromJson(new JSONObject(trimmed));
                            if (ev != null) out.add(ev);
                        } catch (Exception ignoredLine) {
                        }
                    }
                }
            } catch (Exception ignored) {
            }
        }
        Collections.reverse(out);
        return out;
    }

    public static void clearEvents(Context ctx) {
        if (ctx == null) return;
        File dir = ctx.getFilesDir();
        File logFile = new File(dir, LOG_FILE);
        File lockFile = new File(dir, LOCK_FILE);

        synchronized (PROCESS_LOCK) {
            try (RandomAccessFile raf = new RandomAccessFile(lockFile, "rw");
                 FileChannel ch = raf.getChannel();
                 FileLock ignored = ch.lock()) {
                if (logFile.exists()) {
                    logFile.delete();
                }
            } catch (Exception ignored) {
            }
        }
        notifyListeners(ctx);
    }

    private static void compactIfNeededLocked(File logFile) {
        if (!logFile.exists()) return;
        List<String> lines = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(logFile), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    lines.add(line);
                }
            }
        } catch (Exception e) {
            return;
        }
        if (lines.size() <= COMPACT_THRESHOLD) return;

        int start = Math.max(0, lines.size() - MAX_STORED_EVENTS);
        File tmp = new File(logFile.getParentFile(), LOG_FILE + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            for (int i = start; i < lines.size(); i++) {
                out.write((lines.get(i) + "\n").getBytes(StandardCharsets.UTF_8));
            }
            out.getFD().sync();
        } catch (Exception e) {
            tmp.delete();
            return;
        }
        if (!tmp.renameTo(logFile)) {
            if (logFile.exists()) logFile.delete();
            tmp.renameTo(logFile);
        }
    }

    private static void notifyListeners(Context ctx) {
        try {
            Intent intent = new Intent(ACTION_MONITOR_UPDATED);
            intent.setPackage(ctx.getPackageName());
            ctx.sendBroadcast(intent);
        } catch (Exception ignored) {
        }
    }

    private static String nonNull(String s) {
        return s == null ? "" : s;
    }

    private static String truncate(String s, int maxChars) {
        if (s.length() <= maxChars) return s;
        return s.substring(0, maxChars) + "...";
    }
}
