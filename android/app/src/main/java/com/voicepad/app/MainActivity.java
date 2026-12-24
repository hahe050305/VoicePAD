package com.voicepad.app;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(OfflineWhisperPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
