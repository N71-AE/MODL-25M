package ae.n71.modl;

import android.app.Notification;
import android.content.Context;
import android.os.Build;
import android.os.Bundle;
import android.service.notification.NotificationListenerService;
import android.service.notification.StatusBarNotification;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Isolated Android NotificationListenerService (`android:process=":shield"`) that intercepts
 * incoming SMS / WhatsApp / messaging notifications in the background, runs 0.02 ms Rust Tier-0
 * + upgraded Pure-Rust Q8_0 Dual-Engram + `shield_5class.glora` scoring 100% offline, records
 * EVERY scanned message with its source app and provenance into `ModlMonitorStore`, and posts
 * calibrated local alerts for threats.
 */
public class ModlNotificationListener extends NotificationListenerService {

    private static final int DEDUP_MAX = 256;
    private static final long KEY_TTL_MS = 10 * 60 * 1000L;
    private static final long BODY_TTL_MS = 60 * 1000L;

    private static final class LruMap extends LinkedHashMap<String, Long> {
        private final int maxSize;

        LruMap(int maxSize) {
            super(64, 0.75f, true);
            this.maxSize = maxSize;
        }

        @Override
        protected boolean removeEldestEntry(Map.Entry<String, Long> eldest) {
            return size() > maxSize;
        }
    }

    private final ExecutorService bg = Executors.newSingleThreadExecutor();
    private final Object dedupLock = new Object();
    private final LruMap seenNotifKeys = new LruMap(DEDUP_MAX);
    private final LruMap seenBodies = new LruMap(DEDUP_MAX);
    private volatile long listenerBoundTimeMs = System.currentTimeMillis();
    private volatile boolean shieldCoreLoaded = false;

    private void markSeen(String sbnKey, String sender, String body) {
        long now = System.currentTimeMillis();
        synchronized (dedupLock) {
            seenNotifKeys.put(sbnKey + "|" + body, now);
            seenBodies.put(sender + "|" + body, now);
        }
    }

    private boolean ensureShieldEngineLoaded(Context ctx) {
        if (shieldCoreLoaded) {
            return true;
        }
        if (!ModlAssetSync.ensureAllAssetsReady(ctx, null)) {
            return false;
        }
        File dir = ModlAssetSync.getModelDir(ctx);
        File baseGslm = new File(dir, "modl_25m.gslm");
        File engEntry = new File(dir, "modl_25m_engram_entry.engram");
        File engMid = new File(dir, "modl_25m_engram_mid.engram");
        File gtok = new File(dir, "modl_25m_tokenizer.gtok");
        File shieldLora = new File(dir, ModlRouter.SKILL_SHIELD + ".glora");
        if (!baseGslm.exists() || !shieldLora.exists()) {
            return false;
        }
        JSONObject coreRes = ModlNative.loadCore(
                baseGslm.getAbsolutePath(),
                engEntry.getAbsolutePath(),
                engMid.getAbsolutePath(),
                gtok.getAbsolutePath()
        );
        if (!coreRes.optBoolean("ok", false)) {
            return false;
        }
        ModlNative.setEngramEnabled(true);
        JSONObject loraRes = ModlNative.loadAdapter(shieldLora.getAbsolutePath());
        if (!loraRes.optBoolean("ok", false)) {
            return false;
        }
        shieldCoreLoaded = true;
        return true;
    }

    @Override
    public void onListenerConnected() {
        super.onListenerConnected();
        listenerBoundTimeMs = System.currentTimeMillis();
        // Seed dedup cache with already-present tray notifications so reconnects/reboots
        // NEVER trigger a burst of old alerts.
        try {
            StatusBarNotification[] active = getActiveNotifications();
            if (active != null) {
                for (StatusBarNotification existing : active) {
                    if (existing == null || existing.getNotification() == null || existing.getNotification().extras == null) {
                        continue;
                    }
                    Bundle ex = existing.getNotification().extras;
                    String snd = extractSender(ex, existing.getPackageName());
                    String bd = extractBody(ex);
                    if (!bd.isEmpty()) {
                        String k = existing.getKey() != null ? existing.getKey() : String.valueOf(existing.getPackageName());
                        markSeen(k, snd, bd);
                    }
                }
            }
        } catch (Exception ignored) {
        }
        // Pre-warm isolated :shield Q8_0 base + shield_5class.glora once on connect.
        bg.execute(() -> {
            try {
                ensureShieldEngineLoaded(getApplicationContext());
            } catch (Exception ignored) {
            }
        });
    }

    private boolean isDuplicate(String sbnKey, String sender, String body) {
        long now = System.currentTimeMillis();
        String k1 = sbnKey + "|" + body;
        String k2 = sender + "|" + body;
        synchronized (dedupLock) {
            Long prev1 = seenNotifKeys.get(k1);
            if (prev1 != null && (now - prev1) < KEY_TTL_MS) {
                return true;
            }
            Long prev2 = seenBodies.get(k2);
            if (prev2 != null && (now - prev2) < BODY_TTL_MS) {
                return true;
            }
            seenNotifKeys.put(k1, now);
            seenBodies.put(k2, now);
            return false;
        }
    }

    private static String extractSender(Bundle extras, String fallbackPkg) {
        CharSequence titleCs = extras.getCharSequence(Notification.EXTRA_TITLE);
        CharSequence convCs = extras.getCharSequence(Notification.EXTRA_CONVERSATION_TITLE);
        String title = titleCs != null ? titleCs.toString().trim() : "";
        String conv = convCs != null ? convCs.toString().trim() : "";
        if (!conv.isEmpty() && !title.isEmpty() && !conv.equals(title)) {
            return conv + " - " + title;
        }
        if (!title.isEmpty()) return title;
        if (!conv.isEmpty()) return conv;
        return "";
    }

    private static String extractBody(Bundle extras) {
        CharSequence textCs = extras.getCharSequence(Notification.EXTRA_BIG_TEXT);
        if (textCs == null || textCs.toString().trim().isEmpty()) {
            textCs = extras.getCharSequence(Notification.EXTRA_TEXT);
        }
        if (textCs != null && !textCs.toString().trim().isEmpty()) {
            return textCs.toString().trim();
        }
        CharSequence[] lines = extras.getCharSequenceArray(Notification.EXTRA_TEXT_LINES);
        if (lines != null && lines.length > 0) {
            for (int i = lines.length - 1; i >= 0; i--) {
                if (lines[i] != null && !lines[i].toString().trim().isEmpty()) {
                    return lines[i].toString().trim();
                }
            }
        }
        return "";
    }

    private static List<String> jsonStrings(JSONArray arr) {
        List<String> out = new ArrayList<>();
        if (arr == null) return out;
        for (int i = 0; i < arr.length(); i++) {
            String s = arr.optString(i, "").trim();
            if (!s.isEmpty()) out.add(s);
        }
        return out;
    }

    @Override
    public void onNotificationPosted(StatusBarNotification sbn) {
        if (sbn == null) return;
        final String pkg = sbn.getPackageName();
        if (pkg == null
                || pkg.equals(getPackageName())
                || pkg.equals("android")
                || pkg.equals("com.android.systemui")
                || pkg.equals("com.android.providers.downloads")) {
            return;
        }
        Notification notif = sbn.getNotification();
        if (notif == null || notif.extras == null) return;

        // Skip Android group-summary & ongoing status notifications (e.g. "17 new messages")
        if ((notif.flags & (Notification.FLAG_GROUP_SUMMARY | Notification.FLAG_ONGOING_EVENT)) != 0) {
            return;
        }

        // Skip stale pre-existing tray notifications replayed during reconnect/reboot bursts
        final long postTimeMs = sbn.getPostTime() > 0 ? sbn.getPostTime() : System.currentTimeMillis();
        if (sbn.getPostTime() > 0 && sbn.getPostTime() < (listenerBoundTimeMs - 5_000L)) {
            return;
        }

        Bundle extras = notif.extras;
        final String sender = extractSender(extras, pkg);
        final String body = extractBody(extras);
        if (body.length() < 4) return;

        final String sbnKey = sbn.getKey() != null ? sbn.getKey() : pkg;
        if (isDuplicate(sbnKey, sender, body)) {
            return;
        }

        final String channelId = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && notif.getChannelId() != null)
                ? notif.getChannelId()
                : "";
        final String category = notif.category != null ? notif.category : "";
        final Context appCtx = getApplicationContext();
        final String appName = ModlMonitorStore.resolveAppName(appCtx, pkg);
        final String originType = ModlMonitorStore.resolveOriginType(pkg, category, "notification");

        bg.execute(() -> {
            try {
                // Tier-0 Fast Deterministic Guard (~0.02 ms, catches Punycode/homoglyphs/brand spoofs immediately)
                long t0Start = System.nanoTime();
                JSONObject t0 = ModlNative.analyzeTier0(body, sender, false);
                double t0Ms = (System.nanoTime() - t0Start) / 1_000_000.0;

                if (t0.optBoolean("ok", false) && "block".equals(t0.optString("decision", ""))) {
                    double t0Score = Math.max(t0.optDouble("risk_score", 0.90), 0.92);
                    double riskPct = t0Score * 100.0;
                    int stableNotifId = Math.abs((pkg + "|" + sender + "|" + body).hashCode()) & 0x7FFFFFFF;
                    boolean swept = false;
                    if (sbn.getKey() != null) {
                        try {
                            cancelNotification(sbn.getKey());
                            swept = true;
                        } catch (Exception ignored) {
                        }
                    }

                    ModlMonitorStore.MonitorEvent ev = new ModlMonitorStore.MonitorEvent();
                    ev.timestampMs = postTimeMs;
                    ev.sourceType = "notification";
                    ev.appName = appName;
                    ev.packageName = pkg;
                    ev.originType = originType;
                    ev.channelId = channelId;
                    ev.category = category;
                    ev.sender = sender;
                    ev.body = body;
                    ev.verdict = "PHISHING_SCAM";
                    ev.riskPct = riskPct;
                    ev.confidencePct = riskPct;
                    ev.engineTier = "Tier-0 Fast Guard";
                    ev.actionTaken = swept ? "swept" : "alerted";
                    ev.swept = swept;
                    ev.latencyMs = t0Ms;
                    ev.reasons = jsonStrings(t0.optJSONArray("reasons"));
                    ModlMonitorStore.appendEvent(appCtx, ev);

                    ModlRouter.postShieldNotification(
                            appCtx,
                            stableNotifId,
                            sender,
                            body,
                            "PHISHING_SCAM",
                            riskPct,
                            swept,
                            appName,
                            pkg
                    );
                    return;
                }

                // Tier-1 Upgraded Pure-Rust Q8_0 + Dual Flash Engram + balanced shield_5class.glora
                if (!ensureShieldEngineLoaded(appCtx)) {
                    return;
                }
                File dir = ModlAssetSync.getModelDir(appCtx);
                ModlRouter.ShieldOutcome res = ModlRouter.runNativeShield(dir, body);
                if (!res.ok) {
                    shieldCoreLoaded = false;
                    if (ensureShieldEngineLoaded(appCtx)) {
                        res = ModlRouter.runNativeShield(dir, body);
                    }
                }
                if (!res.ok) return;

                double riskProb = res.riskProb;
                double riskPct = riskProb * 100.0;
                String finalVerdict = ModlRouter.calibrateVerdict(res);
                double confPct = ModlRouter.calibratedConfidencePct(res, finalVerdict);

                String actionTaken = "allowed";
                boolean swept = false;

                if ("PHISHING_SCAM".equals(finalVerdict) || "PII_SUSPICIOUS".equals(finalVerdict)) {
                    boolean isHighAlert = "PHISHING_SCAM".equals(finalVerdict);
                    if (isHighAlert && sbn.getKey() != null) {
                        try {
                            cancelNotification(sbn.getKey());
                            swept = true;
                        } catch (Exception ignored) {
                        }
                    }
                    actionTaken = isHighAlert ? (swept ? "swept" : "alerted") : "warned";

                    int stableNotifId = Math.abs((pkg + "|" + sender + "|" + body).hashCode()) & 0x7FFFFFFF;
                    ModlRouter.postShieldNotification(
                            appCtx,
                            stableNotifId,
                            sender,
                            body,
                            finalVerdict,
                            riskPct,
                            swept,
                            appName,
                            pkg
                    );
                }

                // Log EVERY scanned message (threats AND safe/bank/promo) into the live Monitoring feed!
                ModlMonitorStore.MonitorEvent ev = new ModlMonitorStore.MonitorEvent();
                ev.timestampMs = postTimeMs;
                ev.sourceType = "notification";
                ev.appName = appName;
                ev.packageName = pkg;
                ev.originType = originType;
                ev.channelId = channelId;
                ev.category = category;
                ev.sender = sender;
                ev.body = body;
                ev.verdict = finalVerdict;
                ev.riskPct = riskPct;
                ev.confidencePct = confPct;
                ev.engineTier = "Rust Q8_0 Neural";
                ev.actionTaken = actionTaken;
                ev.swept = swept;
                ev.latencyMs = res.latencyMs;
                ModlMonitorStore.appendEvent(appCtx, ev);
            } catch (Exception ignored) {
            }
        });
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        bg.shutdownNow();
    }
}
