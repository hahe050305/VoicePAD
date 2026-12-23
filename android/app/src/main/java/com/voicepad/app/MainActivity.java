package com.voicepad.app;

import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.animation.ObjectAnimator;
import android.animation.PropertyValuesHolder;
import android.os.Bundle;
import android.view.View;
import android.view.animation.AccelerateDecelerateInterpolator;
import androidx.core.splashscreen.SplashScreen;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        SplashScreen splashScreen = SplashScreen.installSplashScreen(this);
        splashScreen.setOnExitAnimationListener(splashScreenView -> {
            View iconView = splashScreenView.getIconView();
            if (iconView != null) {
                ObjectAnimator iconPulse = ObjectAnimator.ofPropertyValuesHolder(
                        iconView,
                        PropertyValuesHolder.ofFloat(View.SCALE_X, 1f, 1.08f, 1f),
                        PropertyValuesHolder.ofFloat(View.SCALE_Y, 1f, 1.08f, 1f),
                        PropertyValuesHolder.ofFloat(View.ALPHA, 1f, 0.72f, 1f)
                );
                iconPulse.setDuration(260L);
                iconPulse.setInterpolator(new AccelerateDecelerateInterpolator());
                iconPulse.start();
            }

            ObjectAnimator fadeOut = ObjectAnimator.ofFloat(splashScreenView.getView(), View.ALPHA, 1f, 0f);
            fadeOut.setStartDelay(180L);
            fadeOut.setDuration(220L);
            fadeOut.setInterpolator(new AccelerateDecelerateInterpolator());
            fadeOut.addListener(new AnimatorListenerAdapter() {
                @Override
                public void onAnimationEnd(Animator animation) {
                    splashScreenView.remove();
                }
            });
            fadeOut.start();
        });

        registerPlugin(OfflineWhisperPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
