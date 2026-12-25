package ae.n71.modl;

import android.content.Context;
import android.content.res.AssetManager;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;

/**
 * Cross-process-safe atomic asset extractor for MODL (25M).
 *
 * Both the main UI process (`ae.n71.modl`) and the background Shield service
 * (`ae.n71.modl:shield`) share `files/modl/`. Using an OS advisory FileLock
 * plus a version stamp guarantees:
 *   1. Upgrading over an older APK atomically replaces stale model/adapter files.
 *   2. Simultaneous startup of MainActivity and ModlNotificationListener never
 *      corrupts a weight file mid-copy.
 */
public final class ModlAssetSync {

    public static final String ASSET_VERSION_STAMP = "modl_1_25m_rust_q8_v15_20261225";
    private static final String MANIFEST_ASSET = "modl/asset_manifest.txt";
    private static final String STAMP_FILE = ".asset_version.stamp";
    private static final String LOCK_FILE = ".asset_sync.lock";

    public static final String[] ALL_ASSETS = {
            "modl_25m.gslm",
            "modl_25m_engram_entry.engram",
            "modl_25m_engram_mid.engram",
            "modl_25m_tokenizer.gtok",
            "shield_5class.glora",
            "router_4class.glora",
            "android_ops_18class.glora"
    };

    public interface ProgressCallback {
        void onAssetProgress(int completed, int total, String assetName);
    }

    private static final Object PROCESS_LOCK = new Object();

    private ModlAssetSync() {}

    public static File getModelDir(Context ctx) {
        return new File(ctx.getFilesDir(), "modl");
    }

    public static boolean ensureAllAssetsReady(Context ctx, ProgressCallback cb) {
        File dir = getModelDir(ctx);
        if (!dir.exists() && !dir.mkdirs() && !dir.exists()) {
            return false;
        }
        synchronized (PROCESS_LOCK) {
            File lockFile = new File(dir, LOCK_FILE);
            try (RandomAccessFile raf = new RandomAccessFile(lockFile, "rw");
                 FileChannel ch = raf.getChannel();
                 FileLock ignored = ch.lock()) {

                String expectedStamp = readApkManifestStamp(ctx);
                boolean upToDate = isStampCurrent(dir, expectedStamp) && allFilesPresent(dir);
                if (upToDate) {
                    if (cb != null) {
                        cb.onAssetProgress(ALL_ASSETS.length, ALL_ASSETS.length, "ready");
                    }
                    return true;
                }

                // Invalidate stamp before replacing files so an interrupted copy always retries cleanly.
                File stamp = new File(dir, STAMP_FILE);
                if (stamp.exists()) {
                    stamp.delete();
                }

                AssetManager am = ctx.getAssets();
                byte[] buf = new byte[65536];
                String pidTag = String.valueOf(android.os.Process.myPid());

                for (int i = 0; i < ALL_ASSETS.length; i++) {
                    String name = ALL_ASSETS[i];
                    File target = new File(dir, name);
                    File tmp = new File(dir, name + "." + pidTag + ".tmp");
                    try (InputStream in = am.open("modl/" + name);
                         FileOutputStream out = new FileOutputStream(tmp)) {
                        int n;
                        while ((n = in.read(buf)) > 0) {
                            out.write(buf, 0, n);
                        }
                        out.getFD().sync();
                    } catch (Exception e) {
                        tmp.delete();
                        return false;
                    }
                    if (!tmp.renameTo(target)) {
                        // Fallback if rename over existing fails on unusual FS
                        if (target.exists() && !target.delete()) {
                            tmp.delete();
                            return false;
                        }
                        if (!tmp.renameTo(target)) {
                            tmp.delete();
                            return false;
                        }
                    }
                    if (cb != null) {
                        cb.onAssetProgress(i + 1, ALL_ASSETS.length, name);
                    }
                }

                if (!writeStamp(dir, expectedStamp)) {
                    return false;
                }
                return allFilesPresent(dir);
            } catch (Exception e) {
                return false;
            }
        }
    }

    private static boolean allFilesPresent(File dir) {
        for (String name : ALL_ASSETS) {
            File f = new File(dir, name);
            if (!f.exists() || f.length() <= 0) {
                return false;
            }
        }
        return true;
    }

    private static String readApkManifestStamp(Context ctx) {
        try (InputStream in = ctx.getAssets().open(MANIFEST_ASSET)) {
            byte[] buf = new byte[4096];
            int total = 0;
            int r;
            while (total < buf.length && (r = in.read(buf, total, buf.length - total)) > 0) {
                total += r;
            }
            String s = new String(buf, 0, total, StandardCharsets.UTF_8).trim();
            if (!s.isEmpty()) return s;
        } catch (Exception ignored) {
        }
        return ASSET_VERSION_STAMP;
    }

    private static boolean isStampCurrent(File dir, String expectedStamp) {
        File stamp = new File(dir, STAMP_FILE);
        if (!stamp.exists() || stamp.length() <= 0 || stamp.length() > 4096) {
            return false;
        }
        try (InputStream in = new java.io.FileInputStream(stamp)) {
            byte[] data = new byte[(int) stamp.length()];
            int off = 0;
            while (off < data.length) {
                int r = in.read(data, off, data.length - off);
                if (r < 0) break;
                off += r;
            }
            String cur = new String(data, 0, off, StandardCharsets.UTF_8).trim();
            return expectedStamp.equals(cur);
        } catch (Exception e) {
            return false;
        }
    }

    private static boolean writeStamp(File dir, String expectedStamp) throws Exception {
        File tmp = new File(dir, STAMP_FILE + "." + android.os.Process.myPid() + ".tmp");
        File dst = new File(dir, STAMP_FILE);
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(expectedStamp.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (tmp.renameTo(dst)) return true;
        if (dst.exists() && !dst.delete()) {
            tmp.delete();
            return false;
        }
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            return false;
        }
        return true;
    }
}
