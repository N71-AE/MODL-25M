package ae.n71.modl;

import android.Manifest;
import android.app.Activity;
import android.app.NotificationManager;
import android.content.BroadcastReceiver;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.text.InputType;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.lang.ref.WeakReference;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.Date;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * MODL — Clean Release Proof-of-Concept UI.
 *
 * Simple, calm, jargon-free on-device proof-of-concept of the MODL architecture:
 *   1. Check suspicious messages & links offline.
 *   2. Automatically warn on incoming scam notifications in the background.
 *   3. Open common phone settings offline.
 * Explicitly communicates that MODL is an architecture proof-of-concept, NOT a general AI chatbot.
 */
public class MainActivity extends Activity {

    // Sharp Architectural Dark Palette + Subtle Warm Gold Brand Accent
    private static final int COL_BG = Color.parseColor("#0A0C10");
    private static final int COL_SURFACE = Color.parseColor("#11141B");
    private static final int COL_SURFACE_ALT = Color.parseColor("#171C26");
    private static final int COL_USER_BUBBLE = Color.parseColor("#1E2534");
    private static final int COL_BORDER = Color.parseColor("#1F2530");
    private static final int COL_GOLD = Color.parseColor("#E0B347");
    private static final int COL_GOLD_DIM = Color.parseColor("#8A6814");
    private static final int COL_GOLD_TINT = Color.parseColor("#241E12");
    private static final int COL_TEXT = Color.parseColor("#F3F4F6");
    private static final int COL_BODY_TEXT = Color.parseColor("#CFD5DF");
    private static final int COL_SUBTEXT = Color.parseColor("#8690A2");
    private static final int COL_GREEN = Color.parseColor("#22C55E");
    private static final int COL_BLUE = Color.parseColor("#3B82F6");
    private static final int COL_PURPLE = Color.parseColor("#94A3B8");
    private static final int COL_AMBER = Color.parseColor("#F59E0B");
    private static final int COL_RED = Color.parseColor("#EF4444");
    private static final int COL_THREAT_ROW = Color.parseColor("#140E11");

    private static final String PREFS_NAME = "modl_release_prefs";
    private static final String KEY_ONBOARDED = "setup_complete_v1";
    private static final String KEY_ARABIC = "ui_arabic";

    private static final int TAB_CHECK = 0;
    private static final int TAB_MONITOR = 1;

    private static final int FILTER_ALL = 0;
    private static final int FILTER_THREATS = 1;
    private static final int FILTER_SAFE = 2;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService monitorExecutor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private File modelDir;
    private boolean isBusy = false;
    private boolean coreReady = false;
    private boolean coreFailed = false;
    private boolean uiArabic = false;
    private int activeTab = TAB_CHECK;
    private int monitorFilter = FILTER_ALL;
    private List<ModlMonitorStore.MonitorEvent> cachedMonitorEvents = new ArrayList<>();
    private final Set<String> expandedEventKeys = new HashSet<>();
    private boolean monitorReceiverRegistered = false;

    private static final class DampedScrollView extends ScrollView {
        DampedScrollView(Context context) {
            super(context);
        }

        @Override
        public void fling(int velocityY) {
            int clamped = Math.max(-2400, Math.min(2400, velocityY / 3));
            super.fling(clamped);
        }
    }

    private static final class MonitorUpdateReceiver extends BroadcastReceiver {
        private final WeakReference<MainActivity> activityRef;

        MonitorUpdateReceiver(MainActivity activity) {
            this.activityRef = new WeakReference<>(activity);
        }

        @Override
        public void onReceive(Context context, Intent intent) {
            MainActivity act = activityRef.get();
            if (act != null && intent != null
                    && ModlMonitorStore.ACTION_MONITOR_UPDATED.equals(intent.getAction())) {
                act.reloadMonitorEvents();
            }
        }
    }

    private final BroadcastReceiver monitorReceiver = new MonitorUpdateReceiver(this);

    // Root container (supports clean LTR/RTL switch)
    private FrameLayout rootFrame;

    // Layer 1: Main Screen (Header + Segmented Tabs + Check View + Monitor View)
    private View statusDot;
    private TextView tvTopStatus;
    private TextView btnTopAction;
    private TextView tabCheckBtn;
    private View tabCheckBar;
    private TextView tabMonitorBtn;
    private View tabMonitorBar;
    private LinearLayout checkTabRoot;
    private LinearLayout monitorTabRoot;
    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private LinearLayout welcomeView;
    private EditText etChatInput;
    private TextView btnSend;

    // Monitor Tab Views
    private TextView tvStatTotalVal;
    private TextView tvStatTotalLbl;
    private TextView tvStatThreatVal;
    private TextView tvStatThreatLbl;
    private TextView tvStatSafeVal;
    private TextView tvStatSafeLbl;
    private TextView filterAllBtn;
    private View filterAllBar;
    private TextView filterThreatsBtn;
    private View filterThreatsBar;
    private TextView filterSafeBtn;
    private View filterSafeBar;
    private TextView btnClearMonitor;
    private ScrollView monitorScroll;
    private LinearLayout monitorFeedContainer;

    // Layer 2: Clean Slide-Over Menu (Status, Language, Setup Guide, About)
    private FrameLayout drawerOverlay;
    private LinearLayout drawerContentHost;

    // Layer 3: Simple 4-Step First-Run Setup Guide
    private LinearLayout onboardingOverlay;
    private LinearLayout onboardCardHost;
    private TextView tvOnboardStepBadge;
    private final View[] onboardStepDots = new View[4];
    private int onboardStep = 0; // 0=Welcome, 1=Alerts, 2=Message Shield, 3=Background
    private boolean modelPrepStarted = false;
    private int modelPrepPct = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Window w = getWindow();
        w.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS);
        w.setStatusBarColor(COL_BG);
        w.setNavigationBarColor(COL_BG);

        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        uiArabic = prefs.getBoolean(KEY_ARABIC, false);
        boolean setupDone = prefs.getBoolean(KEY_ONBOARDED, false);

        modelDir = ModlAssetSync.getModelDir(this);
        ModlRouter.ensureNotificationChannel(this);

        buildRootLayout();
        handleIncomingNotificationIntent(getIntent());
        reloadMonitorEvents();

        if (setupDone) {
            onboardingOverlay.setVisibility(View.GONE);
            bootstrapCore();
        } else {
            onboardStep = 0;
            onboardingOverlay.setVisibility(View.VISIBLE);
            renderOnboardingStep();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        registerMonitorReceiver();
        reloadMonitorEvents();
        if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE) {
            renderOnboardingStep();
        }
        if (drawerOverlay != null && drawerOverlay.getVisibility() == View.VISIBLE) {
            renderDrawerContent();
        }
        refreshTopStatus();
    }

    @Override
    protected void onPause() {
        super.onPause();
        unregisterMonitorReceiver();
    }

    private void registerMonitorReceiver() {
        if (monitorReceiverRegistered) return;
        try {
            IntentFilter filter = new IntentFilter(ModlMonitorStore.ACTION_MONITOR_UPDATED);
            if (Build.VERSION.SDK_INT >= 33) {
                registerReceiver(monitorReceiver, filter, Context.RECEIVER_NOT_EXPORTED);
            } else {
                registerReceiver(monitorReceiver, filter);
            }
            monitorReceiverRegistered = true;
        } catch (Exception ignored) {
        }
    }

    private void unregisterMonitorReceiver() {
        if (!monitorReceiverRegistered) return;
        try {
            unregisterReceiver(monitorReceiver);
        } catch (Exception ignored) {
        }
        monitorReceiverRegistered = false;
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == 42) {
            if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE) {
                renderOnboardingStep();
            }
            if (drawerOverlay != null && drawerOverlay.getVisibility() == View.VISIBLE) {
                renderDrawerContent();
            }
            refreshTopStatus();
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIncomingNotificationIntent(intent);
    }

    @Override
    public void onBackPressed() {
        if (drawerOverlay != null && drawerOverlay.getVisibility() == View.VISIBLE) {
            drawerOverlay.setVisibility(View.GONE);
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        unregisterMonitorReceiver();
        executor.shutdownNow();
        monitorExecutor.shutdownNow();
    }

    // =========================================================================
    // LIVE PERMISSION HELPERS
    // =========================================================================
    private boolean hasPostNotificationsPermission() {
        if (Build.VERSION.SDK_INT < 33) return true;
        return checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED;
    }

    private void requestPostNotifications() {
        if (Build.VERSION.SDK_INT >= 33 && !hasPostNotificationsPermission()) {
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 42);
        }
    }

    private boolean hasNotificationListenerPermission() {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null && Build.VERSION.SDK_INT >= 27) {
                if (nm.isNotificationListenerAccessGranted(new ComponentName(this, ModlNotificationListener.class))) {
                    return true;
                }
            }
        } catch (Exception ignored) {}
        try {
            String enabled = Settings.Secure.getString(getContentResolver(), "enabled_notification_listeners");
            return enabled != null && enabled.contains(getPackageName());
        } catch (Exception e) {
            return false;
        }
    }

    private void openNotificationListenerSettings() {
        try {
            startActivity(new Intent("android.settings.ACTION_NOTIFICATION_LISTENER_SETTINGS"));
        } catch (Exception e) {
            Toast.makeText(
                    this,
                    uiArabic ? "افتح الإعدادات > الإشعارات > الوصول إلى الإشعارات" : "Open Settings > Notifications > Notification access",
                    Toast.LENGTH_LONG
            ).show();
        }
    }

    private boolean hasBatteryUnrestrictedPermission() {
        try {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            return pm != null && pm.isIgnoringBatteryOptimizations(getPackageName());
        } catch (Exception e) {
            return false;
        }
    }

    private void requestBatteryUnrestricted() {
        try {
            Intent i = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS);
            i.setData(Uri.parse("package:" + getPackageName()));
            startActivity(i);
        } catch (Exception e) {
            try {
                startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
            } catch (Exception ignored) {}
        }
    }

    private void setLanguage(boolean arabic) {
        uiArabic = arabic;
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putBoolean(KEY_ARABIC, arabic).apply();
        applyLanguageToMainViews();
        if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE) {
            renderOnboardingStep();
        }
        if (drawerOverlay != null && drawerOverlay.getVisibility() == View.VISIBLE) {
            renderDrawerContent();
        }
    }

    // =========================================================================
    // UI BUILDERS
    // =========================================================================
    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private GradientDrawable pill(int fill, int stroke, int strokeDp, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setCornerRadius(dp(radiusDp));
        if (strokeDp > 0) gd.setStroke(dp(strokeDp), stroke);
        return gd;
    }

    private void buildRootLayout() {
        rootFrame = new FrameLayout(this);
        rootFrame.setBackgroundColor(COL_BG);

        rootFrame.addView(buildMainView(), new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        drawerOverlay = buildDrawerOverlay();
        drawerOverlay.setVisibility(View.GONE);
        rootFrame.addView(drawerOverlay, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        onboardingOverlay = buildOnboardingOverlay();
        onboardingOverlay.setVisibility(View.GONE);
        rootFrame.addView(onboardingOverlay, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        setContentView(rootFrame);
        applyLanguageToMainViews();
    }

    // =========================================================================
    // LAYER 1: SIMPLE, CALM MAIN SCREEN
    // =========================================================================
    private View buildMainView() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setBackgroundColor(COL_BG);

        // Minimal Top Bar: Menu | Brand + Live Shield Status | Clear
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(12), dp(10), dp(12), dp(10));
        topBar.setBackgroundColor(COL_BG);

        TextView btnMenu = makeHeaderIconBtn("\u2630");
        btnMenu.setOnClickListener(v -> {
            hideKeyboard();
            renderDrawerContent();
            drawerOverlay.setVisibility(View.VISIBLE);
        });
        topBar.addView(btnMenu);

        LinearLayout centerBrand = new LinearLayout(this);
        centerBrand.setOrientation(LinearLayout.HORIZONTAL);
        centerBrand.setGravity(Gravity.CENTER);
        centerBrand.setOnClickListener(v -> {
            hideKeyboard();
            renderDrawerContent();
            drawerOverlay.setVisibility(View.VISIBLE);
        });

        TextView tvBrand = new TextView(this);
        tvBrand.setText("MODL");
        tvBrand.setTextColor(COL_TEXT);
        tvBrand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        tvBrand.setTypeface(Typeface.DEFAULT_BOLD);
        centerBrand.addView(tvBrand);

        statusDot = new View(this);
        statusDot.setBackground(pill(COL_AMBER, 0, 0, 5));
        LinearLayout.LayoutParams dotLp = new LinearLayout.LayoutParams(dp(7), dp(7));
        dotLp.setMarginStart(dp(8));
        centerBrand.addView(statusDot, dotLp);

        tvTopStatus = new TextView(this);
        tvTopStatus.setTextColor(COL_SUBTEXT);
        tvTopStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        stLp.setMarginStart(dp(5));
        centerBrand.addView(tvTopStatus, stLp);

        topBar.addView(centerBrand, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnTopAction = makeHeaderIconBtn("+");
        btnTopAction.setOnClickListener(v -> {
            if (activeTab == TAB_MONITOR) {
                reloadMonitorEvents();
            } else {
                clearConversation();
            }
        });
        topBar.addView(btnTopAction);

        col.addView(topBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Sharp full-width underline tab bar: Check | Monitor
        LinearLayout tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        tabBar.setBackgroundColor(COL_BG);

        LinearLayout tabCheckCol = new LinearLayout(this);
        tabCheckCol.setOrientation(LinearLayout.VERTICAL);
        tabCheckCol.setOnClickListener(v -> switchTab(TAB_CHECK));
        tabCheckBtn = new TextView(this);
        tabCheckBtn.setGravity(Gravity.CENTER);
        tabCheckBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tabCheckBtn.setTypeface(Typeface.DEFAULT_BOLD);
        tabCheckBtn.setPadding(dp(8), dp(10), dp(8), dp(9));
        tabCheckCol.addView(tabCheckBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        tabCheckBar = new View(this);
        tabCheckCol.addView(tabCheckBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(2)));
        tabBar.addView(tabCheckCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout tabMonitorCol = new LinearLayout(this);
        tabMonitorCol.setOrientation(LinearLayout.VERTICAL);
        tabMonitorCol.setOnClickListener(v -> switchTab(TAB_MONITOR));
        tabMonitorBtn = new TextView(this);
        tabMonitorBtn.setGravity(Gravity.CENTER);
        tabMonitorBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tabMonitorBtn.setTypeface(Typeface.DEFAULT_BOLD);
        tabMonitorBtn.setPadding(dp(8), dp(10), dp(8), dp(9));
        tabMonitorCol.addView(tabMonitorBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        tabMonitorBar = new View(this);
        tabMonitorCol.addView(tabMonitorBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(2)));
        tabBar.addView(tabMonitorCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        col.addView(tabBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        View div = new View(this);
        div.setBackgroundColor(COL_BORDER);
        col.addView(div, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // Content Frame switching cleanly between Check tab and Monitor tab
        FrameLayout tabContentHost = new FrameLayout(this);

        checkTabRoot = new LinearLayout(this);
        checkTabRoot.setOrientation(LinearLayout.VERTICAL);

        // Center Message Area
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(16), dp(14), dp(16), dp(18));

        welcomeView = new LinearLayout(this);
        welcomeView.setOrientation(LinearLayout.VERTICAL);
        welcomeView.setGravity(Gravity.CENTER);
        chatContainer.addView(welcomeView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        chatScroll.addView(chatContainer, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        checkTabRoot.addView(chatScroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Clean Single-Row Input Bar (Zero Jargon, Zero Model Toggles)
        LinearLayout composerOuter = new LinearLayout(this);
        composerOuter.setOrientation(LinearLayout.VERTICAL);
        composerOuter.setPadding(dp(12), dp(8), dp(12), dp(14));
        composerOuter.setBackgroundColor(COL_BG);

        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setGravity(Gravity.BOTTOM);
        inputRow.setPadding(dp(14), dp(8), dp(8), dp(8));
        inputRow.setBackground(pill(COL_SURFACE, COL_BORDER, 1, 22));

        etChatInput = new EditText(this);
        etChatInput.setHintTextColor(COL_SUBTEXT);
        etChatInput.setTextColor(COL_TEXT);
        etChatInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        etChatInput.setBackground(null);
        etChatInput.setMinLines(1);
        etChatInput.setMaxLines(4);
        etChatInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        etChatInput.setPadding(dp(2), dp(6), dp(8), dp(6));
        inputRow.addView(etChatInput, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnSend = new TextView(this);
        btnSend.setText("\u2191");
        btnSend.setTextColor(COL_BG);
        btnSend.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        btnSend.setTypeface(Typeface.DEFAULT_BOLD);
        btnSend.setGravity(Gravity.CENTER);
        btnSend.setBackground(pill(COL_GOLD, 0, 0, 19));
        btnSend.setOnClickListener(v -> sendUserMessage(etChatInput.getText().toString()));
        inputRow.addView(btnSend, new LinearLayout.LayoutParams(dp(38), dp(38)));

        composerOuter.addView(inputRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        checkTabRoot.addView(composerOuter, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        tabContentHost.addView(checkTabRoot, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        monitorTabRoot = buildMonitorTabView();
        monitorTabRoot.setVisibility(View.GONE);
        tabContentHost.addView(monitorTabRoot, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        col.addView(tabContentHost, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        updateTabVisuals();
        return col;
    }

    private LinearLayout buildMonitorTabView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);

        // Flat single-band summary strip separated by 1dp vertical hairlines
        LinearLayout statsRow = new LinearLayout(this);
        statsRow.setOrientation(LinearLayout.HORIZONTAL);
        statsRow.setBackgroundColor(COL_SURFACE);

        LinearLayout cTotal = makeStatCell();
        tvStatTotalVal = (TextView) cTotal.getChildAt(0);
        tvStatTotalLbl = (TextView) cTotal.getChildAt(1);
        statsRow.addView(cTotal, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        View vDiv1 = new View(this);
        vDiv1.setBackgroundColor(COL_BORDER);
        statsRow.addView(vDiv1, new LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT));

        LinearLayout cThreat = makeStatCell();
        tvStatThreatVal = (TextView) cThreat.getChildAt(0);
        tvStatThreatLbl = (TextView) cThreat.getChildAt(1);
        statsRow.addView(cThreat, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        View vDiv2 = new View(this);
        vDiv2.setBackgroundColor(COL_BORDER);
        statsRow.addView(vDiv2, new LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT));

        LinearLayout cSafe = makeStatCell();
        tvStatSafeVal = (TextView) cSafe.getChildAt(0);
        tvStatSafeLbl = (TextView) cSafe.getChildAt(1);
        statsRow.addView(cSafe, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        root.addView(statsRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        View statsBottom = new View(this);
        statsBottom.setBackgroundColor(COL_BORDER);
        root.addView(statsBottom, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // Sharp flat filter underline bar + right-aligned Clear cell
        LinearLayout filterRow = new LinearLayout(this);
        filterRow.setOrientation(LinearLayout.HORIZONTAL);
        filterRow.setGravity(Gravity.CENTER_VERTICAL);
        filterRow.setBackgroundColor(COL_BG);

        LinearLayout fAll = makeFilterTab(() -> {
            monitorFilter = FILTER_ALL;
            renderMonitorFeed();
        });
        filterAllBtn = (TextView) fAll.getChildAt(0);
        filterAllBar = fAll.getChildAt(1);
        filterRow.addView(fAll, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout fThreats = makeFilterTab(() -> {
            monitorFilter = FILTER_THREATS;
            renderMonitorFeed();
        });
        filterThreatsBtn = (TextView) fThreats.getChildAt(0);
        filterThreatsBar = fThreats.getChildAt(1);
        filterRow.addView(fThreats, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout fSafe = makeFilterTab(() -> {
            monitorFilter = FILTER_SAFE;
            renderMonitorFeed();
        });
        filterSafeBtn = (TextView) fSafe.getChildAt(0);
        filterSafeBar = fSafe.getChildAt(1);
        filterRow.addView(fSafe, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        View clearSep = new View(this);
        clearSep.setBackgroundColor(COL_BORDER);
        filterRow.addView(clearSep, new LinearLayout.LayoutParams(dp(1), dp(18)));

        btnClearMonitor = new TextView(this);
        btnClearMonitor.setTextColor(COL_SUBTEXT);
        btnClearMonitor.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        btnClearMonitor.setGravity(Gravity.CENTER);
        btnClearMonitor.setSingleLine(true);
        btnClearMonitor.setPadding(dp(16), dp(10), dp(16), dp(10));
        btnClearMonitor.setOnClickListener(v -> clearMonitorLog());
        filterRow.addView(btnClearMonitor, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        root.addView(filterRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        View filterBottom = new View(this);
        filterBottom.setBackgroundColor(COL_BORDER);
        root.addView(filterBottom, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // Damped scrollable flat list (smooth drags, prevents wild emulator wheel flings)
        monitorScroll = new DampedScrollView(this);
        monitorScroll.setFillViewport(true);
        monitorFeedContainer = new LinearLayout(this);
        monitorFeedContainer.setOrientation(LinearLayout.VERTICAL);
        monitorFeedContainer.setPadding(0, 0, 0, dp(24));
        monitorScroll.addView(monitorFeedContainer, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        root.addView(monitorScroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        return root;
    }

    private LinearLayout makeStatCell() {
        LinearLayout cell = new LinearLayout(this);
        cell.setOrientation(LinearLayout.VERTICAL);
        cell.setGravity(Gravity.CENTER);
        cell.setPadding(dp(6), dp(9), dp(6), dp(9));

        TextView val = new TextView(this);
        val.setText("0");
        val.setTextColor(COL_TEXT);
        val.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        val.setTypeface(Typeface.DEFAULT_BOLD);
        val.setGravity(Gravity.CENTER);
        cell.addView(val);

        TextView lbl = new TextView(this);
        lbl.setTextColor(COL_SUBTEXT);
        lbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        lbl.setGravity(Gravity.CENTER);
        cell.addView(lbl);
        return cell;
    }

    private LinearLayout makeFilterTab(Runnable onClick) {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setGravity(Gravity.CENTER_HORIZONTAL);
        col.setOnClickListener(v -> onClick.run());

        TextView tv = new TextView(this);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(4), dp(10), dp(4), dp(8));
        col.addView(tv, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        View bar = new View(this);
        col.addView(bar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(2)));
        return col;
    }

    private void switchTab(int tab) {
        activeTab = tab;
        if (tab == TAB_MONITOR) {
            hideKeyboard();
            reloadMonitorEvents();
        }
        updateTabVisuals();
    }

    private void updateTabVisuals() {
        if (tabCheckBtn == null || tabMonitorBtn == null) return;
        boolean onCheck = (activeTab == TAB_CHECK);
        if (checkTabRoot != null) checkTabRoot.setVisibility(onCheck ? View.VISIBLE : View.GONE);
        if (monitorTabRoot != null) monitorTabRoot.setVisibility(onCheck ? View.GONE : View.VISIBLE);

        tabCheckBtn.setText(uiArabic ? "فحص" : "Check");
        int total = cachedMonitorEvents.size();
        String monBase = uiArabic ? "السجل" : "Monitor";
        tabMonitorBtn.setText(total > 0 ? (monBase + "  " + total) : monBase);

        tabCheckBtn.setTextColor(onCheck ? COL_TEXT : COL_SUBTEXT);
        if (tabCheckBar != null) tabCheckBar.setBackgroundColor(onCheck ? COL_GOLD : Color.TRANSPARENT);

        tabMonitorBtn.setTextColor(!onCheck ? COL_TEXT : COL_SUBTEXT);
        if (tabMonitorBar != null) tabMonitorBar.setBackgroundColor(!onCheck ? COL_GOLD : Color.TRANSPARENT);

        if (btnTopAction != null) {
            btnTopAction.setText(onCheck ? "+" : "\u21BB");
        }
    }

    private void reloadMonitorEvents() {
        monitorExecutor.execute(() -> {
            List<ModlMonitorStore.MonitorEvent> loaded = ModlMonitorStore.loadEvents(getApplicationContext());
            mainHandler.post(() -> {
                cachedMonitorEvents = loaded;
                updateTabVisuals();
                renderMonitorFeed();
            });
        });
    }

    private void clearMonitorLog() {
        monitorExecutor.execute(() -> {
            ModlMonitorStore.clearEvents(getApplicationContext());
            mainHandler.post(() -> {
                cachedMonitorEvents = new ArrayList<>();
                expandedEventKeys.clear();
                updateTabVisuals();
                renderMonitorFeed();
                Toast.makeText(
                        this,
                        uiArabic ? "تم مسح السجل" : "Cleared",
                        Toast.LENGTH_SHORT
                ).show();
            });
        });
    }

    private void renderMonitorFeed() {
        if (monitorFeedContainer == null) return;

        int total = cachedMonitorEvents.size();
        int threats = 0;
        int safe = 0;
        for (ModlMonitorStore.MonitorEvent ev : cachedMonitorEvents) {
            if (ev.isThreat()) threats++;
            else safe++;
        }

        if (tvStatTotalVal != null) {
            tvStatTotalVal.setText(String.valueOf(total));
            tvStatTotalVal.setTextColor(COL_TEXT);
            tvStatTotalLbl.setText(uiArabic ? "الرسائل" : "Messages");

            tvStatThreatVal.setText(String.valueOf(threats));
            tvStatThreatVal.setTextColor(threats > 0 ? COL_RED : COL_SUBTEXT);
            tvStatThreatLbl.setText(uiArabic ? "محظورة" : "Blocked");

            tvStatSafeVal.setText(String.valueOf(safe));
            tvStatSafeVal.setTextColor(safe > 0 ? COL_GREEN : COL_SUBTEXT);
            tvStatSafeLbl.setText(uiArabic ? "مسموحة" : "Allowed");
        }

        styleFilterTab(filterAllBtn, filterAllBar, uiArabic ? "الكل" : "All", monitorFilter == FILTER_ALL);
        styleFilterTab(filterThreatsBtn, filterThreatsBar, uiArabic ? "محظورة" : "Blocked", monitorFilter == FILTER_THREATS);
        styleFilterTab(filterSafeBtn, filterSafeBar, uiArabic ? "مسموحة" : "Allowed", monitorFilter == FILTER_SAFE);
        if (btnClearMonitor != null) {
            btnClearMonitor.setText(uiArabic ? "مسح" : "Clear");
            btnClearMonitor.setVisibility(total > 0 ? View.VISIBLE : View.INVISIBLE);
        }

        monitorFeedContainer.removeAllViews();

        List<ModlMonitorStore.MonitorEvent> filtered = new ArrayList<>();
        for (ModlMonitorStore.MonitorEvent ev : cachedMonitorEvents) {
            if (monitorFilter == FILTER_THREATS && !ev.isThreat()) continue;
            if (monitorFilter == FILTER_SAFE && ev.isThreat()) continue;
            filtered.add(ev);
        }

        if (filtered.isEmpty()) {
            LinearLayout empty = new LinearLayout(this);
            empty.setOrientation(LinearLayout.VERTICAL);
            empty.setGravity(Gravity.CENTER);
            empty.setPadding(dp(24), dp(48), dp(24), dp(36));

            TextView title = new TextView(this);
            title.setText(total == 0
                    ? (uiArabic ? "لا توجد رسائل بعد" : "No messages yet")
                    : (uiArabic ? "لا توجد رسائل هنا" : "Nothing in this filter"));
            title.setTextColor(COL_TEXT);
            title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
            title.setTypeface(Typeface.DEFAULT_BOLD);
            title.setGravity(Gravity.CENTER);
            empty.addView(title, lpBlock(0, 6));

            TextView desc = new TextView(this);
            desc.setText(uiArabic
                    ? "ستظهر الرسائل الواردة هنا فور وصولها مع اسم التطبيق والقرار."
                    : "Incoming messages appear here with their source app and decision.");
            desc.setTextColor(COL_SUBTEXT);
            desc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            desc.setGravity(Gravity.CENTER);
            empty.addView(desc, lpBlock(0, 14));

            if (!hasNotificationListenerPermission()) {
                TextView btnGrant = makeOnboardBtn(
                        uiArabic ? "تفعيل مراقبة الإشعارات" : "Enable Notification Access",
                        true,
                        this::openNotificationListenerSettings
                );
                empty.addView(btnGrant, lpBlock(4, 0));
            }

            monitorFeedContainer.addView(empty, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            return;
        }

        for (ModlMonitorStore.MonitorEvent ev : filtered) {
            monitorFeedContainer.addView(buildMonitorEventRow(ev), new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            View hr = new View(this);
            hr.setBackgroundColor(COL_BORDER);
            monitorFeedContainer.addView(hr, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
        }
    }

    private void styleFilterTab(TextView tab, View bar, String label, boolean selected) {
        if (tab == null || bar == null) return;
        tab.setText(label);
        tab.setTextColor(selected ? COL_TEXT : COL_SUBTEXT);
        bar.setBackgroundColor(selected ? COL_GOLD : Color.TRANSPARENT);
    }

    private static String eventKey(ModlMonitorStore.MonitorEvent ev) {
        return ev.timestampMs + "|" + (ev.sender == null ? "" : ev.sender) + "|"
                + (ev.body == null ? 0 : ev.body.hashCode());
    }

    private LinearLayout buildMonitorEventRow(final ModlMonitorStore.MonitorEvent ev) {
        final int col = verdictColor(ev.verdict);
        final boolean threat = ev.isThreat();
        final String key = eventKey(ev);
        final boolean expanded = expandedEventKeys.contains(key);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setBackgroundColor(threat ? COL_THREAT_ROW : COL_BG);

        // Sharp 3dp left status stripe
        View stripe = new View(this);
        stripe.setBackgroundColor(col);
        row.addView(stripe, new LinearLayout.LayoutParams(dp(3), ViewGroup.LayoutParams.MATCH_PARENT));

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(14), dp(11), dp(16), dp(11));

        // Line 1: Crisp Verdict | Plain Action | Time
        LinearLayout topLine = new LinearLayout(this);
        topLine.setOrientation(LinearLayout.HORIZONTAL);
        topLine.setGravity(Gravity.CENTER_VERTICAL);

        TextView tvVerdict = new TextView(this);
        tvVerdict.setText(shortVerdictLabel(ev.verdict, uiArabic));
        tvVerdict.setTextColor(col);
        tvVerdict.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        tvVerdict.setTypeface(Typeface.DEFAULT_BOLD);
        topLine.addView(tvVerdict);

        TextView tvOutcome = new TextView(this);
        tvOutcome.setText(shortActionLabel(ev.actionTaken, uiArabic));
        tvOutcome.setTextColor(threat ? COL_TEXT : COL_SUBTEXT);
        tvOutcome.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        LinearLayout.LayoutParams outLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        outLp.setMarginStart(dp(10));
        topLine.addView(tvOutcome, outLp);

        View flex = new View(this);
        topLine.addView(flex, new LinearLayout.LayoutParams(0, dp(1), 1f));

        TextView tvTime = new TextView(this);
        tvTime.setText(formatEventTime(ev.timestampMs));
        tvTime.setTextColor(COL_SUBTEXT);
        tvTime.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        topLine.addView(tvTime);

        content.addView(topLine, lpBlock(0, 4));

        // Line 2: Clean Sender + Source App (zero package IDs, zero channel IDs)
        LinearLayout originLine = new LinearLayout(this);
        originLine.setOrientation(LinearLayout.HORIZONTAL);
        originLine.setGravity(Gravity.CENTER_VERTICAL);

        String cleanSender = displaySender(ev, uiArabic);
        String cleanApp = displayAppName(ev, uiArabic);

        TextView tvSender = new TextView(this);
        tvSender.setText(cleanSender);
        tvSender.setTextColor(COL_TEXT);
        tvSender.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        tvSender.setTypeface(Typeface.DEFAULT_BOLD);
        tvSender.setSingleLine(true);
        tvSender.setEllipsize(TextUtils.TruncateAt.END);
        tvSender.setLayoutDirection((uiArabic || ModlRouter.isArabic(cleanSender))
                ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        tvSender.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        originLine.addView(tvSender, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        if (!cleanApp.isEmpty() && !cleanApp.equalsIgnoreCase(cleanSender)) {
            TextView tvApp = new TextView(this);
            tvApp.setText(cleanApp);
            tvApp.setTextColor(COL_SUBTEXT);
            tvApp.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            tvApp.setSingleLine(true);
            LinearLayout.LayoutParams aLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            aLp.setMarginStart(dp(12));
            originLine.addView(tvApp, aLp);
        }

        content.addView(originLine, lpBlock(0, 4));

        // Line 3: Direct Message Body (2 lines compact, tap row to expand full text)
        final TextView tvBody = new TextView(this);
        tvBody.setText(cleanBodyDisplay(ev, uiArabic));
        tvBody.setTextColor(COL_BODY_TEXT);
        tvBody.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tvBody.setLineSpacing(dp(2), 1.0f);
        tvBody.setLayoutDirection(ModlRouter.isArabic(ev.body) ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        tvBody.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        if (!expanded) {
            tvBody.setMaxLines(2);
            tvBody.setEllipsize(TextUtils.TruncateAt.END);
        }
        content.addView(tvBody);

        // Plain-English expanded note (hidden by default; shown cleanly on tap)
        final String plainNote = buildPlainReasonNote(ev, uiArabic);
        final TextView tvDetail = new TextView(this);
        tvDetail.setText(plainNote);
        tvDetail.setTextColor(threat ? COL_AMBER : COL_SUBTEXT);
        tvDetail.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        tvDetail.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        tvDetail.setVisibility((expanded && !plainNote.isEmpty()) ? View.VISIBLE : View.GONE);
        content.addView(tvDetail, lpBlock(6, 0));

        row.addView(content, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        row.setOnClickListener(v -> {
            if (expandedEventKeys.contains(key)) {
                expandedEventKeys.remove(key);
                tvBody.setMaxLines(2);
                tvBody.setEllipsize(TextUtils.TruncateAt.END);
                tvDetail.setVisibility(View.GONE);
            } else {
                expandedEventKeys.add(key);
                tvBody.setMaxLines(Integer.MAX_VALUE);
                tvBody.setEllipsize(null);
                if (!plainNote.isEmpty()) {
                    tvDetail.setVisibility(View.VISIBLE);
                }
            }
        });

        row.setOnLongClickListener(v -> {
            try {
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null && ev.body != null && !ev.body.isEmpty()) {
                    cm.setPrimaryClip(ClipData.newPlainText("MODL message", ev.body));
                    Toast.makeText(this, uiArabic ? "تم النسخ" : "Copied", Toast.LENGTH_SHORT).show();
                    return true;
                }
            } catch (Exception ignored) {
            }
            return false;
        });

        return row;
    }

    private String displaySender(ModlMonitorStore.MonitorEvent ev, boolean ar) {
        String s = ev.sender == null ? "" : ev.sender.trim();
        boolean looksLikePkg = !s.isEmpty() && ((ev.packageName != null && s.equals(ev.packageName))
                || (s.contains(".") && !s.contains(" ") && (s.startsWith("com.") || s.startsWith("org.") || s.startsWith("ae.") || s.startsWith("net."))));
        if (s.isEmpty() || looksLikePkg) {
            if ("manual".equals(ev.sourceType)) {
                return ar ? "فحص يدوي" : "Manual check";
            }
            return ar ? "مرسل مخفي" : "Hidden sender";
        }
        return s;
    }

    private String displayAppName(ModlMonitorStore.MonitorEvent ev, boolean ar) {
        if ("manual".equals(ev.sourceType)) {
            return ar ? "فحص يدوي" : "Manual";
        }
        if (ev.appName != null && !ev.appName.trim().isEmpty()) {
            return ev.appName.trim();
        }
        return ar ? "إشعار" : "Notification";
    }

    private String cleanBodyDisplay(ModlMonitorStore.MonitorEvent ev, boolean ar) {
        String b = ev.body == null ? "" : ev.body.trim();
        if ("Sensitive notification content hidden".equalsIgnoreCase(b)) {
            return ar ? "أخفى نظام أندرويد نص رسالة رمز التحقق" : "Android hid this code notification";
        }
        return b;
    }

    private String buildPlainReasonNote(ModlMonitorStore.MonitorEvent ev, boolean ar) {
        if (ev.reasons != null && !ev.reasons.isEmpty()) {
            List<String> labels = new ArrayList<>();
            for (String raw : ev.reasons) {
                String low = raw == null ? "" : raw.toLowerCase(Locale.US);
                String human;
                if (low.contains("punycode") || low.contains("homograph") || low.contains("homoglyph")) {
                    human = ar ? "رابط مخادع بحروف متشابهة" : "Lookalike web address";
                } else if (low.contains("brand_domain_mismatch")) {
                    human = ar ? "رابط ينتحل جهة رسمية" : "Fake brand link";
                } else if (low.contains("suspicious_tld")) {
                    human = ar ? "نطاق ويب مشبوه" : "Suspicious link";
                } else if (low.contains("zero_width") || low.contains("bidi")) {
                    human = ar ? "نص مخفي للتضليل" : "Hidden spoof characters";
                } else {
                    human = ar ? "رابط غير موثوق" : "Unsafe link";
                }
                if (!labels.contains(human)) {
                    labels.add(human);
                }
            }
            if (!labels.isEmpty()) {
                return TextUtils.join(", ", labels);
            }
        }
        if ("Sensitive notification content hidden".equalsIgnoreCase(ev.body == null ? "" : ev.body.trim())) {
            return ar ? "يمنع أندرويد قراءة رسائل رموز التحقق" : "Android blocks third-party apps from reading OTP alerts";
        }
        if (ev.isThreat()) {
            return ar ? "تم اكتشاف نمط احتيال على الجهاز" : "Scam pattern detected on device";
        }
        return "";
    }

    private String shortVerdictLabel(String verdict, boolean ar) {
        if (verdict == null) return ar ? "آمنة" : "Safe";
        if (verdict.contains("PHISH")) return ar ? "احتيال" : "Scam";
        if (verdict.contains("SUSP") || verdict.contains("PII")) return ar ? "مشبوهة" : "Suspicious";
        if (verdict.contains("PROMO")) return ar ? "إعلان" : "Promo";
        if (verdict.contains("TRANS")) return ar ? "بنكي" : "Bank";
        return ar ? "آمنة" : "Safe";
    }

    private String shortActionLabel(String action, boolean ar) {
        if ("swept".equals(action) || "alerted".equals(action)) {
            return ar ? "تم الحظر" : "Blocked";
        }
        if ("warned".equals(action)) {
            return ar ? "تحذير" : "Warning";
        }
        if ("manual".equals(action)) {
            return ar ? "يدوي" : "Checked";
        }
        return ar ? "مسموح" : "Allowed";
    }

    private String formatEventTime(long tsMs) {
        if (tsMs <= 0) return "";
        Date d = new Date(tsMs);
        Calendar now = Calendar.getInstance();
        Calendar ev = Calendar.getInstance();
        ev.setTime(d);
        boolean sameDay = now.get(Calendar.YEAR) == ev.get(Calendar.YEAR)
                && now.get(Calendar.DAY_OF_YEAR) == ev.get(Calendar.DAY_OF_YEAR);
        SimpleDateFormat fmt = new SimpleDateFormat(sameDay ? "HH:mm" : "MMM d", Locale.US);
        return fmt.format(d);
    }

    private void applyLanguageToMainViews() {
        if (rootFrame != null) {
            rootFrame.setLayoutDirection(uiArabic ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        }
        if (etChatInput != null) {
            etChatInput.setHint(uiArabic
                    ? "الصق رسالة مشبوهة أو اطلب فتح إعداد..."
                    : "Paste a message to check, or ask for a setting...");
        }
        rebuildWelcomeCard();
        updateTabVisuals();
        renderMonitorFeed();
        refreshTopStatus();
    }

    private void rebuildWelcomeCard() {
        if (welcomeView == null) return;
        welcomeView.removeAllViews();
        welcomeView.setPadding(dp(12), dp(24), dp(12), dp(24));

        TextView icon = new TextView(this);
        icon.setText("\uD83D\uDEE1\uFE0F");
        icon.setTextSize(TypedValue.COMPLEX_UNIT_SP, 38);
        icon.setGravity(Gravity.CENTER);
        welcomeView.addView(icon, lpBlock(0, 8));

        TextView badge = new TextView(this);
        badge.setText(uiArabic ? "نموذج تجريبي لبنية MODL" : "MODL ARCHITECTURE · PROOF OF CONCEPT");
        badge.setTextColor(COL_GOLD);
        badge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        badge.setTypeface(Typeface.DEFAULT_BOLD);
        badge.setPadding(dp(12), dp(5), dp(12), dp(5));
        badge.setBackground(pill(COL_GOLD_TINT, COL_GOLD_DIM, 1, 16));
        LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        bLp.gravity = Gravity.CENTER_HORIZONTAL;
        bLp.bottomMargin = dp(12);
        welcomeView.addView(badge, bLp);

        TextView tvHead = new TextView(this);
        tvHead.setText(uiArabic ? "حماية فورية دون إنترنت" : "Private Offline Protection");
        tvHead.setTextColor(COL_TEXT);
        tvHead.setTextSize(TypedValue.COMPLEX_UNIT_SP, 21);
        tvHead.setTypeface(Typeface.DEFAULT_BOLD);
        tvHead.setGravity(Gravity.CENTER);
        welcomeView.addView(tvHead, lpBlock(0, 8));

        TextView tvNotice = new TextView(this);
        tvNotice.setText(uiArabic
                ? "هذا التطبيق نموذج تجريبي خفيف يوضح بنية MODL على جهازك — وليس تطبيق محادثة ذكاء اصطناعي عامة."
                : "This app is a proof-of-concept of the MODL architecture — it is not a general-purpose AI chatbot.");
        tvNotice.setTextColor(COL_SUBTEXT);
        tvNotice.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tvNotice.setLineSpacing(dp(3), 1.0f);
        tvNotice.setGravity(Gravity.CENTER);
        welcomeView.addView(tvNotice, lpBlock(0, 20));

        // Simple 2-item "What MODL Can Do" card
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(16), dp(14), dp(16), dp(14));
        card.setBackground(pill(COL_SURFACE, COL_BORDER, 1, 16));

        addScopeRow(card, "\uD83D\uDD0D",
                uiArabic ? "فحص الرسائل والروابط" : "Check suspicious messages",
                uiArabic ? "الصق أي رسالة واتساب أو SMS للتأكد منها دون إنترنت، وتعمل الحماية تلقائياً في الخلفية."
                         : "Paste any SMS or WhatsApp message to check for scams, plus automatic background alerts.");

        View sep = new View(this);
        sep.setBackgroundColor(COL_BORDER);
        card.addView(sep, lpDivider());

        addScopeRow(card, "\u2699\uFE0F",
                uiArabic ? "فتح إعدادات الهاتف" : "Open phone settings",
                uiArabic ? "اطلب فتح الواي فاي، السطوع، توفير البطارية، البلوتوث، أو إعدادات الخصوصية."
                         : "Ask to open Wi-Fi, brightness, battery saver, Bluetooth, storage, or privacy settings.");

        welcomeView.addView(card, lpBlock(0, 8));
    }

    private void addScopeRow(LinearLayout parent, String emoji, String title, String desc) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.TOP);

        TextView tvE = new TextView(this);
        tvE.setText(emoji);
        tvE.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        LinearLayout.LayoutParams eLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        eLp.setMarginEnd(dp(12));
        row.addView(tvE, eLp);

        LinearLayout txt = new LinearLayout(this);
        txt.setOrientation(LinearLayout.VERTICAL);
        TextView t1 = new TextView(this);
        t1.setText(title);
        t1.setTextColor(COL_TEXT);
        t1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        t1.setTypeface(Typeface.DEFAULT_BOLD);
        t1.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        TextView t2 = new TextView(this);
        t2.setText(desc);
        t2.setTextColor(COL_SUBTEXT);
        t2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        t2.setLineSpacing(dp(2), 1.0f);
        t2.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        txt.addView(t1, lpBlock(0, 3));
        txt.addView(t2);
        row.addView(txt, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        parent.addView(row);
    }

    private TextView makeHeaderIconBtn(String symbol) {
        TextView btn = new TextView(this);
        btn.setText(symbol);
        btn.setTextColor(COL_TEXT);
        btn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        btn.setGravity(Gravity.CENTER);
        btn.setBackground(pill(COL_SURFACE, COL_BORDER, 1, 2));
        btn.setLayoutParams(new LinearLayout.LayoutParams(dp(38), dp(38)));
        return btn;
    }

    private void refreshTopStatus() {
        if (tvTopStatus == null || statusDot == null) return;
        if (isBusy) return;
        if (coreFailed) {
            setTopState(uiArabic ? "خطأ في التجهيز" : "Setup Error", COL_RED, false);
        } else if (!coreReady) {
            setTopState(uiArabic ? "جاري التجهيز..." : "Starting...", COL_AMBER, false);
        } else if (hasNotificationListenerPermission() && hasPostNotificationsPermission()) {
            setTopState(uiArabic ? "محمي دون إنترنت" : "Protected · Offline", COL_GREEN, false);
        } else {
            setTopState(uiArabic ? "أكمل الإعداد" : "Finish Setup", COL_AMBER, false);
        }
    }

    private void setTopState(String label, int dotColor, boolean busy) {
        isBusy = busy;
        if (statusDot != null) statusDot.setBackground(pill(dotColor, 0, 0, 5));
        if (tvTopStatus != null) tvTopStatus.setText(label);
        if (btnSend != null) btnSend.setAlpha(busy ? 0.45f : 1.0f);
    }

    private void hideWelcome() {
        if (welcomeView != null && welcomeView.getVisibility() != View.GONE) {
            welcomeView.setVisibility(View.GONE);
        }
    }

    private void clearConversation() {
        if (isBusy) return;
        chatContainer.removeAllViews();
        welcomeView.setVisibility(View.VISIBLE);
        chatContainer.addView(welcomeView);
    }

    private void scrollChatBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    // =========================================================================
    // LAYER 2: CLEAN SIMPLE MENU (ZERO DEV / TEST CONTROLS)
    // =========================================================================
    private FrameLayout buildDrawerOverlay() {
        FrameLayout overlay = new FrameLayout(this);
        overlay.setBackgroundColor(Color.parseColor("#B0000000"));
        overlay.setOnClickListener(v -> overlay.setVisibility(View.GONE));

        ScrollView panelScroll = new ScrollView(this);
        panelScroll.setBackgroundColor(COL_SURFACE);
        panelScroll.setFillViewport(true);
        panelScroll.setOnClickListener(v -> {});

        drawerContentHost = new LinearLayout(this);
        drawerContentHost.setOrientation(LinearLayout.VERTICAL);
        drawerContentHost.setPadding(dp(18), dp(22), dp(18), dp(24));
        panelScroll.addView(drawerContentHost);

        FrameLayout.LayoutParams pLp = new FrameLayout.LayoutParams(dp(300), ViewGroup.LayoutParams.MATCH_PARENT);
        pLp.gravity = Gravity.START;
        overlay.addView(panelScroll, pLp);
        return overlay;
    }

    private void renderDrawerContent() {
        if (drawerContentHost == null) return;
        drawerContentHost.removeAllViews();

        // Header
        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView tvH = new TextView(this);
        tvH.setText(uiArabic ? "الحماية والإعدادات" : "Protection & Settings");
        tvH.setTextColor(COL_TEXT);
        tvH.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        tvH.setTypeface(Typeface.DEFAULT_BOLD);
        hdr.addView(tvH, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView tvClose = new TextView(this);
        tvClose.setText("\u2715");
        tvClose.setTextColor(COL_SUBTEXT);
        tvClose.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        tvClose.setPadding(dp(8), dp(4), dp(8), dp(4));
        tvClose.setOnClickListener(v -> drawerOverlay.setVisibility(View.GONE));
        hdr.addView(tvClose);
        drawerContentHost.addView(hdr, lpBlock(0, 16));

        // Live Protection Status Rows
        addSectionHeader(drawerContentHost, uiArabic ? "حالة الحماية" : "PROTECTION STATUS");
        addPermStatusRow(drawerContentHost,
                uiArabic ? "تنبيهات التحذير" : "Warning Alerts",
                hasPostNotificationsPermission(),
                this::requestPostNotifications);
        addPermStatusRow(drawerContentHost,
                uiArabic ? "فحص الرسائل الواردة" : "Live Message Protection",
                hasNotificationListenerPermission(),
                this::openNotificationListenerSettings);
        addPermStatusRow(drawerContentHost,
                uiArabic ? "العمل المستمر في الخلفية" : "Background Protection",
                hasBatteryUnrestrictedPermission(),
                this::requestBatteryUnrestricted);

        View sep1 = new View(this);
        sep1.setBackgroundColor(COL_BORDER);
        drawerContentHost.addView(sep1, lpDivider());

        // Language
        addSectionHeader(drawerContentHost, uiArabic ? "اللغة" : "LANGUAGE");
        LinearLayout lRow = new LinearLayout(this);
        lRow.setOrientation(LinearLayout.HORIZONTAL);
        lRow.addView(makeSmallToggleBtn("English", !uiArabic, () -> setLanguage(false)), lpWeight(0));
        lRow.addView(makeSmallToggleBtn("\u0627\u0644\u0639\u0631\u0628\u064A\u0629", uiArabic, () -> setLanguage(true)), lpWeight(8));
        drawerContentHost.addView(lRow, lpBlock(0, 14));

        // Replay Setup Guide
        drawerContentHost.addView(makeMenuBtn(
                uiArabic ? "إعادة عرض دليل الإعداد" : "Open Setup Guide",
                () -> {
                    drawerOverlay.setVisibility(View.GONE);
                    onboardStep = 0;
                    onboardingOverlay.setVisibility(View.VISIBLE);
                    renderOnboardingStep();
                }
        ), lpBlock(0, 16));

        View sep2 = new View(this);
        sep2.setBackgroundColor(COL_BORDER);
        drawerContentHost.addView(sep2, lpDivider());

        // Honest About Card
        addSectionHeader(drawerContentHost, uiArabic ? "حول MODL" : "ABOUT MODL");
        LinearLayout about = new LinearLayout(this);
        about.setOrientation(LinearLayout.VERTICAL);
        about.setPadding(dp(12), dp(12), dp(12), dp(12));
        about.setBackground(pill(COL_SURFACE_ALT, COL_BORDER, 1, 12));
        TextView tvA = new TextView(this);
        tvA.setText(uiArabic
                ? "هذا التطبيق نموذج تجريبي يوضح فكرة بنية MODL للعمل المحلي دون إنترنت في فحص الرسائل المشبوهة وفتح إعدادات الجهاز.\n\nهو ليس تطبيق محادثة ذكاء اصطناعي عامة، ولا يرسل أي بيانات خارج هاتفك."
                : "MODL is a proof-of-concept demonstrating the MODL on-device architecture for offline scam checking and device settings.\n\nIt is not a general-purpose AI chatbot, and your messages never leave your phone.");
        tvA.setTextColor(COL_SUBTEXT);
        tvA.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tvA.setLineSpacing(dp(2), 1.0f);
        about.addView(tvA);
        drawerContentHost.addView(about);
    }

    private void addSectionHeader(LinearLayout parent, String title) {
        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(COL_SUBTEXT);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        parent.addView(tv, lpBlock(4, 8));
    }

    private void addPermStatusRow(LinearLayout parent, String label, boolean ok, Runnable onFix) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(dp(12), dp(11), dp(12), dp(11));
        row.setBackground(pill(COL_SURFACE_ALT, ok ? COL_BORDER : COL_GOLD_DIM, 1, 11));

        TextView tvL = new TextView(this);
        tvL.setText(label);
        tvL.setTextColor(COL_TEXT);
        tvL.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        row.addView(tvL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView tvS = new TextView(this);
        tvS.setText(ok ? (uiArabic ? "\u2713 مفعل" : "\u2713 On") : (uiArabic ? "تفعيل" : "Enable"));
        tvS.setTextColor(ok ? COL_GREEN : COL_GOLD);
        tvS.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tvS.setTypeface(Typeface.DEFAULT_BOLD);
        row.addView(tvS);

        if (!ok) {
            row.setOnClickListener(v -> onFix.run());
        }
        parent.addView(row, lpBlock(0, 8));
    }

    private TextView makeSmallToggleBtn(String label, boolean active, Runnable onClick) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setGravity(Gravity.CENTER);
        tv.setTextColor(active ? COL_BG : COL_TEXT);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(10), dp(9), dp(10), dp(9));
        tv.setBackground(pill(active ? COL_GOLD : COL_SURFACE_ALT, active ? COL_GOLD : COL_BORDER, 1, 10));
        tv.setOnClickListener(v -> onClick.run());
        return tv;
    }

    private TextView makeMenuBtn(String label, Runnable onClick) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(COL_GOLD);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(12), dp(11), dp(12), dp(11));
        tv.setBackground(pill(COL_GOLD_TINT, COL_GOLD_DIM, 1, 11));
        tv.setOnClickListener(v -> onClick.run());
        return tv;
    }

    // =========================================================================
    // LAYER 3: SIMPLE 4-STEP FIRST-RUN SETUP GUIDE (ZERO JARGON / ZERO TESTS)
    // =========================================================================
    private LinearLayout buildOnboardingOverlay() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);
        root.setPadding(dp(22), dp(26), dp(22), dp(22));
        root.setClickable(true);
        root.setFocusable(true);

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        TextView brand = new TextView(this);
        brand.setText("MODL");
        brand.setTextColor(COL_GOLD);
        brand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        brand.setTypeface(Typeface.DEFAULT_BOLD);
        brand.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        brand.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        top.addView(brand, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        tvOnboardStepBadge = new TextView(this);
        tvOnboardStepBadge.setTextColor(COL_SUBTEXT);
        tvOnboardStepBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        top.addView(tvOnboardStepBadge);
        root.addView(top, lpBlock(0, 12));

        LinearLayout dots = new LinearLayout(this);
        dots.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < 4; i++) {
            View bar = new View(this);
            bar.setBackground(pill(COL_SURFACE_ALT, 0, 0, 3));
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, dp(5), 1f);
            if (i > 0) blp.setMarginStart(dp(6));
            dots.addView(bar, blp);
            onboardStepDots[i] = bar;
        }
        root.addView(dots, lpBlock(0, 18));

        ScrollView sc = new ScrollView(this);
        sc.setFillViewport(true);
        onboardCardHost = new LinearLayout(this);
        onboardCardHost.setOrientation(LinearLayout.VERTICAL);
        sc.addView(onboardCardHost);
        root.addView(sc, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        return root;
    }

    private void renderOnboardingStep() {
        if (onboardCardHost == null) return;
        onboardCardHost.removeAllViews();
        tvOnboardStepBadge.setText((uiArabic ? "الخطوة " : "Step ") + (onboardStep + 1) + " / 4");
        for (int i = 0; i < 4; i++) {
            int c = (i < onboardStep) ? COL_GREEN : (i == onboardStep ? COL_GOLD : COL_SURFACE_ALT);
            onboardStepDots[i].setBackground(pill(c, 0, 0, 3));
        }

        if (onboardStep == 0) {
            renderStep0Welcome();
        } else if (onboardStep == 1) {
            renderStep1Alerts();
        } else if (onboardStep == 2) {
            renderStep2MessageShield();
        } else {
            renderStep3Background();
        }
    }

    private TextView makeOnboardBtn(String text, boolean primary, Runnable onClick) {
        TextView btn = new TextView(this);
        btn.setText(text);
        btn.setGravity(Gravity.CENTER);
        btn.setTextColor(primary ? COL_BG : COL_TEXT);
        btn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        btn.setTypeface(Typeface.DEFAULT_BOLD);
        btn.setPadding(dp(16), dp(14), dp(16), dp(14));
        btn.setBackground(pill(primary ? COL_GOLD : COL_SURFACE_ALT, primary ? COL_GOLD : COL_BORDER, 1, 14));
        btn.setOnClickListener(v -> onClick.run());
        return btn;
    }

    private TextView makeStatusPill(String text, boolean granted) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(granted ? COL_GREEN : COL_AMBER);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(12), dp(6), dp(12), dp(6));
        tv.setBackground(pill(COL_SURFACE_ALT, granted ? COL_GREEN : COL_AMBER, 1, 20));
        return tv;
    }

    private void addOnboardTitle(LinearLayout parent, String icon, String title, String subtitle) {
        TextView tvI = new TextView(this);
        tvI.setText(icon);
        tvI.setTextSize(TypedValue.COMPLEX_UNIT_SP, 38);
        tvI.setGravity(Gravity.CENTER);
        parent.addView(tvI, lpBlock(4, 10));

        TextView tvT = new TextView(this);
        tvT.setText(title);
        tvT.setTextColor(COL_TEXT);
        tvT.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        tvT.setTypeface(Typeface.DEFAULT_BOLD);
        tvT.setGravity(Gravity.CENTER);
        parent.addView(tvT, lpBlock(0, 8));

        TextView tvS = new TextView(this);
        tvS.setText(subtitle);
        tvS.setTextColor(COL_SUBTEXT);
        tvS.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tvS.setLineSpacing(dp(3), 1.0f);
        tvS.setGravity(Gravity.CENTER);
        parent.addView(tvS, lpBlock(0, 18));
    }

    private void renderStep0Welcome() {
        addOnboardTitle(
                onboardCardHost,
                "\uD83D\uDEE1\uFE0F",
                uiArabic ? "أهلاً بك في MODL" : "Welcome to MODL",
                uiArabic
                        ? "نموذج تجريبي خفيف يوضح بنية MODL على جهازك لحماية الرسائل وفتح إعدادات الهاتف دون إنترنت."
                        : "A lightweight offline proof-of-concept of the MODL architecture for checking suspicious messages and opening phone settings."
        );

        // Language picker
        LinearLayout langRow = new LinearLayout(this);
        langRow.setOrientation(LinearLayout.HORIZONTAL);
        langRow.addView(makeOnboardBtn("English", !uiArabic, () -> setLanguage(false)), lpWeight(0));
        langRow.addView(makeOnboardBtn("\u0627\u0644\u0639\u0631\u0628\u064A\u0629", uiArabic, () -> setLanguage(true)), lpWeight(10));
        onboardCardHost.addView(langRow, lpBlock(0, 16));

        // Clear, honest proof-of-concept & privacy notice (ZERO jargon!)
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(16), dp(14), dp(16), dp(14));
        card.setBackground(pill(COL_SURFACE, COL_GOLD_DIM, 1, 16));

        TextView tvBadge = new TextView(this);
        tvBadge.setText(uiArabic ? "ملاحظة مهمة" : "WHAT THIS APP IS");
        tvBadge.setTextColor(COL_GOLD);
        tvBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tvBadge.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(tvBadge, lpBlock(0, 6));

        TextView tvBody = new TextView(this);
        tvBody.setText(uiArabic
                ? "• هذا نموذج تجريبي يوضح بنية MODL — وليس تطبيق محادثة ذكاء اصطناعي عامة.\n• يفحص الرسائل المشبوهة ويساعدك على فتح إعدادات الهاتف فقط.\n• يعمل بالكامل دون إنترنت، ورسائلك لا تغادر هاتفك أبداً."
                : "• Proof of concept for the MODL architecture — not a full AI chat assistant.\n• Built specifically to spot suspicious messages and open phone settings.\n• Works completely offline. Your messages never leave your phone.");
        tvBody.setTextColor(COL_TEXT);
        tvBody.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tvBody.setLineSpacing(dp(4), 1.0f);
        card.addView(tvBody);
        onboardCardHost.addView(card, lpBlock(0, 20));

        if (modelPrepStarted && !coreReady) {
            LinearLayout progBox = new LinearLayout(this);
            progBox.setOrientation(LinearLayout.VERTICAL);
            progBox.setPadding(dp(14), dp(12), dp(14), dp(12));
            progBox.setBackground(pill(COL_SURFACE, COL_GOLD_DIM, 1, 14));

            TextView tvP = new TextView(this);
            tvP.setText((uiArabic ? "جاري تجهيز الحماية المحلية... " : "Setting up offline protection... ") + modelPrepPct + "%");
            tvP.setTextColor(COL_GOLD);
            tvP.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            tvP.setTypeface(Typeface.DEFAULT_BOLD);
            progBox.addView(tvP, lpBlock(0, 8));

            LinearLayout track = new LinearLayout(this);
            track.setBackground(pill(COL_SURFACE_ALT, 0, 0, 5));
            View fill = new View(this);
            fill.setBackground(pill(COL_GOLD, 0, 0, 5));
            float frac = Math.max(0.08f, Math.min(1.0f, modelPrepPct / 100.0f));
            track.addView(fill, new LinearLayout.LayoutParams(0, dp(8), frac));
            track.addView(new View(this), new LinearLayout.LayoutParams(0, dp(8), Math.max(0.001f, 1.0f - frac)));
            progBox.addView(track);
            onboardCardHost.addView(progBox, lpBlock(0, 10));
        } else {
            onboardCardHost.addView(makeOnboardBtn(
                    uiArabic ? "ابدأ الإعداد  \u2190" : "Get Started  \u2192",
                    true,
                    () -> {
                        if (coreReady) {
                            onboardStep = 1;
                            renderOnboardingStep();
                        } else {
                            bootstrapCore();
                        }
                    }
            ), lpBlock(4, 8));
        }
    }

    private void renderStep1Alerts() {
        boolean granted = hasPostNotificationsPermission();
        addOnboardTitle(
                onboardCardHost,
                "\uD83D\uDD14",
                uiArabic ? "السماح بتنبيهات التحذير" : "Allow Warning Alerts",
                uiArabic
                        ? "حتى يتمكن MODL من إظهار تحذير واضح فور وصول رسالة مشبوهة."
                        : "So MODL can show you a clear warning banner whenever a suspicious message arrives."
        );

        LinearLayout centerPill = new LinearLayout(this);
        centerPill.setGravity(Gravity.CENTER);
        centerPill.addView(makeStatusPill(
                granted ? (uiArabic ? "\u2713 تم السماح بالتنبيهات" : "\u2713 Alerts Enabled")
                        : (uiArabic ? "مطلوب للتنبيهات" : "Permission Needed"),
                granted
        ));
        onboardCardHost.addView(centerPill, lpBlock(0, 22));

        if (!granted) {
            onboardCardHost.addView(makeOnboardBtn(
                    uiArabic ? "السماح بالتنبيهات" : "Allow Alerts",
                    true,
                    this::requestPostNotifications
            ), lpBlock(0, 10));
        }
        onboardCardHost.addView(makeOnboardBtn(
                granted ? (uiArabic ? "التالي  \u2190" : "Continue  \u2192")
                        : (uiArabic ? "لاحقاً" : "Not now"),
                granted,
                () -> { onboardStep = 2; renderOnboardingStep(); }
        ), lpBlock(0, 8));
    }

    private void renderStep2MessageShield() {
        boolean granted = hasNotificationListenerPermission();
        addOnboardTitle(
                onboardCardHost,
                "\uD83D\uDCAC",
                uiArabic ? "تفعيل حماية الرسائل" : "Turn On Message Protection",
                uiArabic
                        ? "فعّل خيار «MODL Message Shield» من الشاشة التالية لفحص إشعارات الرسائل الواردة تلقائياً."
                        : "Enable 'MODL Message Shield' on the next screen so incoming message alerts can be checked automatically."
        );

        LinearLayout privCard = new LinearLayout(this);
        privCard.setOrientation(LinearLayout.VERTICAL);
        privCard.setPadding(dp(16), dp(14), dp(16), dp(14));
        privCard.setBackground(pill(COL_SURFACE, COL_BORDER, 1, 14));

        TextView tvTitle = new TextView(this);
        tvTitle.setText(uiArabic ? "خصوصيتك محفوظة" : "YOUR PRIVACY");
        tvTitle.setTextColor(COL_GOLD);
        tvTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tvTitle.setTypeface(Typeface.DEFAULT_BOLD);
        privCard.addView(tvTitle, lpBlock(0, 6));

        TextView tvBody = new TextView(this);
        tvBody.setText(uiArabic
                ? "• يتم فحص الإشعارات داخل هاتفك فقط.\n• لا يتم إرسال أو مشاركة أي رسالة عبر الإنترنت.\n• يمكنك إيقاف هذه الميزة في أي وقت."
                : "• Notifications are checked privately on your device.\n• No message content is ever uploaded or shared.\n• You can turn this off anytime in Android settings.");
        tvBody.setTextColor(COL_TEXT);
        tvBody.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tvBody.setLineSpacing(dp(3), 1.0f);
        privCard.addView(tvBody);
        onboardCardHost.addView(privCard, lpBlock(0, 18));

        LinearLayout centerPill = new LinearLayout(this);
        centerPill.setGravity(Gravity.CENTER);
        centerPill.addView(makeStatusPill(
                granted ? (uiArabic ? "\u2713 حماية الرسائل مفعلة" : "\u2713 Message Protection Active")
                        : (uiArabic ? "اختر MODL Message Shield وفعّله" : "Enable MODL Message Shield below"),
                granted
        ));
        onboardCardHost.addView(centerPill, lpBlock(0, 18));

        if (!granted) {
            onboardCardHost.addView(makeOnboardBtn(
                    uiArabic ? "فتح إعدادات الإشعارات" : "Open Notification Access",
                    true,
                    this::openNotificationListenerSettings
            ), lpBlock(0, 10));
        }
        onboardCardHost.addView(makeOnboardBtn(
                granted ? (uiArabic ? "التالي  \u2190" : "Continue  \u2192")
                        : (uiArabic ? "لاحقاً" : "Not now"),
                granted,
                () -> { onboardStep = 3; renderOnboardingStep(); }
        ), lpBlock(0, 8));
    }

    private void renderStep3Background() {
        boolean battOk = hasBatteryUnrestrictedPermission();
        addOnboardTitle(
                onboardCardHost,
                "\u26A1",
                uiArabic ? "العمل المستمر في الخلفية" : "Keep Active in Background",
                uiArabic
                        ? "اسمح للتطبيق بالعمل في الخلفية حتى لا يوقفه الهاتف أثناء عدم الاستخدام."
                        : "Allow MODL to stay active in the background so Android does not pause protection while your phone sleeps."
        );

        LinearLayout centerPill = new LinearLayout(this);
        centerPill.setGravity(Gravity.CENTER);
        centerPill.addView(makeStatusPill(
                battOk ? (uiArabic ? "\u2713 الحماية المستمرة مفعلة" : "\u2713 Background Protection Active")
                       : (uiArabic ? "اختياري — موصى به" : "Optional · Recommended"),
                battOk
        ));
        onboardCardHost.addView(centerPill, lpBlock(0, 22));

        if (!battOk) {
            onboardCardHost.addView(makeOnboardBtn(
                    uiArabic ? "السماح بالعمل في الخلفية" : "Allow Background Protection",
                    true,
                    this::requestBatteryUnrestricted
            ), lpBlock(0, 10));
        }

        onboardCardHost.addView(makeOnboardBtn(
                uiArabic ? "إنهاء وفتح MODL" : "Finish & Open MODL",
                battOk,
                () -> {
                    getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putBoolean(KEY_ONBOARDED, true).apply();
                    onboardingOverlay.setVisibility(View.GONE);
                    if (!coreReady && !modelPrepStarted) {
                        bootstrapCore();
                    }
                    refreshTopStatus();
                }
        ), lpBlock(4, 12));
    }

    // =========================================================================
    // OFFLINE ENGINE BOOTSTRAP & MESSAGE CHECKING
    // =========================================================================
    private void bootstrapCore() {
        coreFailed = false;
        setTopState(uiArabic ? "جاري التجهيز..." : "Starting...", COL_AMBER, true);
        modelPrepStarted = true;
        modelPrepPct = 10;
        if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE && onboardStep == 0) {
            renderOnboardingStep();
        }
        executor.execute(() -> {
            try {
                boolean synced = ModlAssetSync.ensureAllAssetsReady(
                        getApplicationContext(),
                        (done, total, name) -> {
                            final int pct = 15 + (done * 70) / Math.max(1, total);
                            mainHandler.post(() -> {
                                modelPrepPct = pct;
                                if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE && onboardStep == 0) {
                                    renderOnboardingStep();
                                }
                            });
                        }
                );
                if (!synced) {
                    throw new IllegalStateException("Asset sync failed");
                }
                mainHandler.post(() -> {
                    modelPrepPct = 92;
                    if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE && onboardStep == 0) {
                        renderOnboardingStep();
                    }
                });
                if (!loadCoreSync()) {
                    throw new IllegalStateException("Native core load failed");
                }
                mainHandler.post(() -> {
                    modelPrepPct = 100;
                    if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE && onboardStep == 0) {
                        onboardStep = 1;
                        renderOnboardingStep();
                    }
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isBusy = false;
                    coreReady = false;
                    coreFailed = true;
                    modelPrepStarted = false;
                    setTopState(uiArabic ? "خطأ في التجهيز" : "Setup Error", COL_RED, false);
                    Toast.makeText(this, uiArabic ? "تعذر تجهيز الحماية المحلية" : "Could not initialize offline protection", Toast.LENGTH_LONG).show();
                    if (onboardingOverlay != null && onboardingOverlay.getVisibility() == View.VISIBLE) {
                        renderOnboardingStep();
                    }
                });
            }
        });
    }

    private boolean loadCoreSync() {
        String gslm = new File(modelDir, "modl_25m.gslm").getAbsolutePath();
        String eng = new File(modelDir, "modl_25m_engram_entry.engram").getAbsolutePath();
        String engMid = new File(modelDir, "modl_25m_engram_mid.engram").getAbsolutePath();
        String gtok = new File(modelDir, "modl_25m_tokenizer.gtok").getAbsolutePath();

        JSONObject res = ModlNative.loadCore(gslm, eng, engMid, gtok);
        if (!res.optBoolean("ok", false)) {
            return false;
        }
        ModlNative.setEngramEnabled(true);
        File shieldLora = new File(modelDir, ModlRouter.SKILL_SHIELD + ".glora");
        if (!shieldLora.exists()) {
            return false;
        }
        JSONObject loraRes = ModlNative.loadAdapter(shieldLora.getAbsolutePath());
        if (!loraRes.optBoolean("ok", false)) {
            return false;
        }
        coreReady = true;
        coreFailed = false;
        mainHandler.post(() -> {
            isBusy = false;
            refreshTopStatus();
        });
        return true;
    }

    private void handleIncomingNotificationIntent(Intent intent) {
        if (intent == null) return;
        String openTab = intent.getStringExtra(ModlRouter.EXTRA_OPEN_TAB);
        String sender = intent.getStringExtra(ModlRouter.EXTRA_INTERCEPTED_SENDER);
        String body = intent.getStringExtra(ModlRouter.EXTRA_INTERCEPTED_BODY);
        String verdict = intent.getStringExtra(ModlRouter.EXTRA_INTERCEPTED_VERDICT);
        if (sender != null && body != null && verdict != null) {
            double risk = intent.getDoubleExtra(ModlRouter.EXTRA_INTERCEPTED_RISK, 0.0);
            intent.removeExtra(ModlRouter.EXTRA_INTERCEPTED_BODY);
            hideWelcome();
            addInterceptedMessageCard(sender, body, verdict, risk);
            switchTab(TAB_MONITOR);
        } else if ("monitor".equals(openTab)) {
            intent.removeExtra(ModlRouter.EXTRA_OPEN_TAB);
            switchTab(TAB_MONITOR);
        }
    }

    private void sendUserMessage(String rawText) {
        if (isBusy || !coreReady) return;
        final String text = rawText == null ? "" : rawText.trim();
        if (text.isEmpty()) return;

        final boolean ar = uiArabic || ModlRouter.isArabic(text);
        hideKeyboard();
        etChatInput.setText("");
        hideWelcome();
        addUserBubble(text);
        final TextView thinkingView = addThinkingBubble(ar);
        scrollChatBottom();
        setTopState(ar ? "جاري الفحص..." : "Checking...", COL_GOLD, true);

        executor.execute(() -> {
            // Always run 0.02 ms Rust Tier-0 guard first so bare phishing URLs / homoglyphs never bypass Shield!
            long t0Start = System.nanoTime();
            JSONObject t0 = ModlNative.analyzeTier0(text, "Manual Input", false);
            double t0Ms = (System.nanoTime() - t0Start) / 1_000_000.0;
            if (t0.optBoolean("ok", false) && "block".equals(t0.optString("decision", ""))) {
                double riskPct = Math.max(t0.optDouble("risk_score", 0.90), 0.92) * 100.0;
                ModlMonitorStore.MonitorEvent ev = new ModlMonitorStore.MonitorEvent();
                ev.timestampMs = System.currentTimeMillis();
                ev.sourceType = "manual";
                ev.appName = "MODL";
                ev.packageName = getPackageName();
                ev.originType = "Manual Check";
                ev.sender = ar ? "فحص يدوي" : "Manual Input";
                ev.body = text;
                ev.verdict = "PHISHING_SCAM";
                ev.riskPct = riskPct;
                ev.confidencePct = riskPct;
                ev.engineTier = "Tier-0 Fast Guard";
                ev.actionTaken = "manual";
                ev.swept = false;
                ev.latencyMs = t0Ms;
                JSONArray rArr = t0.optJSONArray("reasons");
                if (rArr != null) {
                    for (int i = 0; i < rArr.length(); i++) {
                        String item = rArr.optString(i, "").trim();
                        if (!item.isEmpty()) ev.reasons.add(item);
                    }
                }
                ModlMonitorStore.appendEvent(getApplicationContext(), ev);
                mainHandler.post(() -> {
                    chatContainer.removeView(thinkingView);
                    isBusy = false;
                    refreshTopStatus();
                    addShieldReplyBubble(ar ? "فحص الرسائل" : "Message Check", "PHISHING_SCAM", riskPct, ar);
                    scrollChatBottom();
                });
                return;
            }

            ModlRouter.RouteDecision route = ModlRouter.decideSkill(modelDir, text, true, true, true, true);
            if (ModlRouter.SKILL_SHIELD.equals(route.adapterKey)) {
                ModlRouter.ShieldOutcome s = ModlRouter.runNativeShield(modelDir, text);
                final String finalVerdict = s.ok ? ModlRouter.calibrateVerdict(s) : "SAFE_PERSONAL";
                if (s.ok) {
                    ModlMonitorStore.MonitorEvent ev = new ModlMonitorStore.MonitorEvent();
                    ev.timestampMs = System.currentTimeMillis();
                    ev.sourceType = "manual";
                    ev.appName = "MODL";
                    ev.packageName = getPackageName();
                    ev.originType = "Manual Check";
                    ev.sender = ar ? "فحص يدوي" : "Manual Input";
                    ev.body = text;
                    ev.verdict = finalVerdict;
                    ev.riskPct = s.riskProb * 100.0;
                    ev.confidencePct = ModlRouter.calibratedConfidencePct(s, finalVerdict);
                    ev.engineTier = "Rust Q8_0 Neural";
                    ev.actionTaken = "manual";
                    ev.swept = false;
                    ev.latencyMs = s.latencyMs;
                    ModlMonitorStore.appendEvent(getApplicationContext(), ev);
                }
                mainHandler.post(() -> {
                    chatContainer.removeView(thinkingView);
                    isBusy = false;
                    refreshTopStatus();
                    if (!s.ok) {
                        addAssistantTextBubble(ar ? "خطأ" : "Error", ar ? "تعذر فحص الرسالة." : "Could not check this message.", null, null, ar);
                    } else {
                        addShieldReplyBubble(ar ? "فحص الرسائل" : "Message Check", finalVerdict, s.riskProb * 100.0, ar);
                    }
                    scrollChatBottom();
                });
            } else if (ModlRouter.SKILL_OPS.equals(route.adapterKey)) {
                ModlRouter.OpsOutcome o = ModlRouter.runAndroidOps18(modelDir, text);
                mainHandler.post(() -> {
                    chatContainer.removeView(thinkingView);
                    isBusy = false;
                    refreshTopStatus();
                    if (!o.ok) {
                        addAssistantTextBubble(ar ? "خطأ" : "Error", ar ? "تعذر فتح الإعداد." : "Could not find that setting.", null, null, ar);
                    } else if (route.confidence < 0.85 || o.confidence < 0.25) {
                        String reply = ModlRouter.deterministicGuidanceReply(text, true);
                        addAssistantTextBubble("MODL", reply, null, null, ar);
                    } else {
                        Intent settingsIntent = ModlRouter.buildVerifiedSettingsIntent(this, o.intentAction);
                        String settingLabel = ModlRouter.friendlySettingName(o.classIdx, ar);
                        String friendly = ar
                                ? "يمكنك فتح هذا الإعداد مباشرة: " + settingLabel
                                : "Here is the matching phone setting: " + settingLabel;
                        addAssistantTextBubble(ar ? "إعدادات الهاتف" : "Phone Settings", friendly, settingsIntent, settingLabel, ar);
                    }
                    scrollChatBottom();
                });
            } else {
                boolean isUnsupported = ModlRouter.SKILL_UNSUPPORTED.equals(route.adapterKey);
                String reply = ModlRouter.deterministicGuidanceReply(text, isUnsupported);
                mainHandler.post(() -> {
                    chatContainer.removeView(thinkingView);
                    isBusy = false;
                    refreshTopStatus();
                    addAssistantTextBubble("MODL", reply, null, null, ar);
                    scrollChatBottom();
                });
            }
        });
    }

    // =========================================================================
    // MESSAGE BUBBLES & CARDS
    // =========================================================================
    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setGravity(Gravity.END);
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(COL_TEXT);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        tv.setPadding(dp(14), dp(10), dp(14), dp(10));
        tv.setBackground(pill(COL_USER_BUBBLE, 0, 0, 16));
        tv.setMaxWidth(dp(280));
        tv.setLayoutDirection(ModlRouter.isArabic(text) ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        tv.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        wrap.addView(tv);
        chatContainer.addView(wrap, lpBlock(4, 12));
    }

    private TextView addThinkingBubble(boolean ar) {
        TextView tv = new TextView(this);
        tv.setText(ar ? "جاري الفحص..." : "Checking...");
        tv.setTextColor(COL_GOLD);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setPadding(dp(4), dp(6), dp(4), dp(10));
        chatContainer.addView(tv);
        return tv;
    }

    private void addAssistantTextBubble(String tagLabel, String body, final Intent optionalSettingsIntent, String friendlySettingName, boolean ar) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);

        TextView tag = new TextView(this);
        tag.setText(tagLabel);
        tag.setTextColor(COL_GOLD);
        tag.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tag.setTypeface(Typeface.DEFAULT_BOLD);
        box.addView(tag, lpBlock(0, 4));

        TextView tv = new TextView(this);
        tv.setText(body);
        tv.setTextColor(COL_TEXT);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        tv.setLineSpacing(dp(3), 1.0f);
        tv.setTextIsSelectable(true);
        box.addView(tv);

        if (optionalSettingsIntent != null) {
            TextView btnOpen = new TextView(this);
            String label = (friendlySettingName != null && !friendlySettingName.isEmpty())
                    ? friendlySettingName
                    : (ar ? "الإعدادات" : "Settings");
            btnOpen.setText(ar ? ("فتح " + label + "  \u2190") : ("Open " + label + "  \u2192"));
            btnOpen.setTextColor(COL_BG);
            btnOpen.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            btnOpen.setTypeface(Typeface.DEFAULT_BOLD);
            btnOpen.setPadding(dp(14), dp(10), dp(14), dp(10));
            btnOpen.setBackground(pill(COL_GOLD, 0, 0, 12));
            btnOpen.setOnClickListener(v -> {
                try {
                    startActivity(optionalSettingsIntent);
                } catch (Exception e) {
                    Toast.makeText(this, ar ? "تعذر فتح الإعداد على هذا الجهاز" : "Cannot open setting on this device", Toast.LENGTH_SHORT).show();
                }
            });
            LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            bLp.topMargin = dp(10);
            box.addView(btnOpen, bLp);
        }

        chatContainer.addView(box, lpBlock(2, 16));
    }

    private void addShieldReplyBubble(String tagLabel, String verdict, double riskPct, boolean ar) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);

        TextView tag = new TextView(this);
        tag.setText(tagLabel);
        tag.setTextColor(COL_GOLD);
        tag.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tag.setTypeface(Typeface.DEFAULT_BOLD);
        box.addView(tag, lpBlock(0, 6));

        int col = verdictColor(verdict);
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        card.setBackground(pill(COL_SURFACE, col, 1, 14));

        TextView headline = new TextView(this);
        headline.setText(localizedVerdict(verdict, ar));
        headline.setTextColor(col);
        headline.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        headline.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(headline);

        TextView advice = new TextView(this);
        advice.setText(plainAdvice(verdict, riskPct, ar));
        advice.setTextColor(COL_TEXT);
        advice.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        advice.setLineSpacing(dp(2), 1.0f);
        LinearLayout.LayoutParams aLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        aLp.topMargin = dp(5);
        card.addView(advice, aLp);

        box.addView(card);
        chatContainer.addView(box, lpBlock(2, 16));
    }

    private void addInterceptedMessageCard(String sender, String body, String verdict, double riskPct) {
        boolean ar = uiArabic || ModlRouter.isArabic(body);
        int col = verdictColor(verdict);
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        card.setBackground(pill(COL_SURFACE, col, 1, 14));

        TextView badge = new TextView(this);
        badge.setText((ar ? "رسالة واردة  ·  " : "INCOMING ALERT  ·  ") + sender);
        badge.setTextColor(col);
        badge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        badge.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(badge, lpBlock(0, 5));

        TextView msg = new TextView(this);
        msg.setText("\"" + body + "\"");
        msg.setTextColor(COL_TEXT);
        msg.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        msg.setLayoutDirection(ModlRouter.isArabic(body) ? View.LAYOUT_DIRECTION_RTL : View.LAYOUT_DIRECTION_LTR);
        msg.setTextAlignment(View.TEXT_ALIGNMENT_VIEW_START);
        card.addView(msg, lpBlock(0, 8));

        TextView vLine = new TextView(this);
        vLine.setText(localizedVerdict(verdict, ar) + " — " + plainAdvice(verdict, riskPct, ar));
        vLine.setTextColor(COL_SUBTEXT);
        vLine.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        card.addView(vLine);

        chatContainer.addView(card, lpBlock(4, 14));
    }

    private String localizedVerdict(String verdict, boolean ar) {
        if (!ar) return ModlRouter.humanVerdict(verdict);
        if (verdict == null) return "رسالة آمنة";
        if (verdict.contains("PHISH")) return "احتيال محتمل";
        if (verdict.contains("SUSP") || verdict.contains("PII")) return "رسالة مشبوهة — تأكد أولاً";
        if (verdict.contains("PROMO")) return "رسالة إعلانية";
        if (verdict.contains("TRANS")) return "تنبيه بنكي أو رمز تحقق";
        return "رسالة آمنة";
    }

    private String plainAdvice(String verdict, double riskPct, boolean ar) {
        if (verdict.contains("PHISH")) {
            return ar
                    ? "تبدو هذه الرسالة احتيالية. لا تضغط على الروابط ولا تشارك أي رموز أو تحوّل أموالاً."
                    : "This looks like a scam. Do not tap links, share codes, or transfer money.";
        }
        if (verdict.contains("SUSP") || verdict.contains("PII")) {
            return ar
                    ? "طلب غير معتاد. تواصل مع المرسل مباشرة عبر رقم موثوق قبل اتخاذ أي إجراء."
                    : "Unusual request. Call the sender directly on a trusted number before acting.";
        }
        if (verdict.contains("PROMO")) {
            return ar
                    ? "تبدو رسالة تسويقية أو إعلانية — لم تظهر مؤشرات احتيال."
                    : "Looks like a promotional or marketing message — no scam signs found.";
        }
        if (verdict.contains("TRANS")) {
            return ar
                    ? "يبدو تنبيهاً بنكياً عادياً. تذكّر ألا تشارك رموز التحقق مع أي شخص."
                    : "Looks like a normal bank alert or code. Never share verification codes with anyone.";
        }
        return ar
                ? "لم يتم العثور على مؤشرات احتيال في هذه الرسالة."
                : "No scam or phishing signs found in this message.";
    }

    private int verdictColor(String verdict) {
        if (verdict == null) return COL_GREEN;
        if (verdict.contains("PHISH")) return COL_RED;
        if (verdict.contains("SUSP") || verdict.contains("PII")) return COL_AMBER;
        if (verdict.contains("PROMO")) return COL_PURPLE;
        if (verdict.contains("TRANS")) return COL_BLUE;
        return COL_GREEN;
    }

    private void hideKeyboard() {
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null && etChatInput != null && etChatInput.getWindowToken() != null) {
            imm.hideSoftInputFromWindow(etChatInput.getWindowToken(), 0);
        }
    }

    private LinearLayout.LayoutParams lpBlock(int topDp, int bottomDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(topDp);
        lp.bottomMargin = dp(bottomDp);
        return lp;
    }

    private LinearLayout.LayoutParams lpDivider() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
        lp.topMargin = dp(12);
        lp.bottomMargin = dp(12);
        return lp;
    }

    private LinearLayout.LayoutParams lpWeight(int startDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        if (startDp > 0) lp.setMarginStart(dp(startDp));
        return lp;
    }
}
