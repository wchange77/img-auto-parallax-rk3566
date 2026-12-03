package com.wchange.parallax;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.view.KeyEvent;

/**
 * RK3566 viewer: a fullscreen WebView showing the gallery.
 *
 * Self-contained build: the whole gallery is bundled under assets/gallery, so the APK
 * runs without a server or adb reverse:
 *
 *   ./android/build.sh
 *   adb install -r android/build/parallax-viewer.apk
 *   adb shell am start -n com.wchange.parallax/.MainActivity
 *
 * Point it at a dev server instead (needs `adb reverse tcp:8787 tcp:8787`):
 *   adb shell am start -n com.wchange.parallax/.MainActivity -e url "http://127.0.0.1:8787/gallery/"
 */
public class MainActivity extends Activity {
    private WebView web;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(Color.BLACK);
        getWindow().setNavigationBarColor(Color.BLACK);

        web = new WebView(this);
        web.setBackgroundColor(Color.BLACK);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        // the gallery is bundled under assets/gallery; file:// needs these two to read siblings
        s.setAllowFileAccessFromFileURLs(true);
        s.setAllowUniversalAccessFromFileURLs(true);
        if (getIntent() != null && getIntent().hasExtra("url"))
            web.loadUrl(getIntent().getStringExtra("url"));
        else
            web.loadUrl("file:///android_asset/gallery/index.html");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView v, String url) {
                v.loadUrl(url);
                return true;
            }
        });
        // The board is a TV-ish tablet: the remote sends DPAD keys, and a WebView that never
        // gets focus silently swallows them. Forward them to the page ourselves.
        web.setFocusable(true);
        web.setFocusableInTouchMode(true);
        web.requestFocus();
        setContentView(web);
        WebView.setWebContentsDebuggingEnabled(true);
    }

    private void run(String js) {
        if (web != null)
            web.evaluateJavascript(js, null);
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (event.getAction() != KeyEvent.ACTION_DOWN)
            return super.dispatchKeyEvent(event);
        switch (event.getKeyCode()) {
            case KeyEvent.KEYCODE_DPAD_RIGHT:
                run("window.__gallery && window.__gallery.step(1)");
                return true;
            case KeyEvent.KEYCODE_DPAD_LEFT:
                run("window.__gallery && window.__gallery.step(-1)");
                return true;
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_ENTER:
                run("window.__gallery && window.__gallery.toggleDepth()");
                return true;
            default:
                return super.dispatchKeyEvent(event);
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            getWindow().getDecorView().setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                | View.SYSTEM_UI_FLAG_FULLSCREEN
                | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        }
    }

    @Override
    protected void onDestroy() {
        if (web != null) web.destroy();
        super.onDestroy();
    }
}
