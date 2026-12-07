package edu.wsu.harss;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.hardware.*;
import android.os.Bundle;
import android.view.*;
import android.widget.*;

import java.io.*;
import java.util.Arrays;
import java.util.Locale;
import java.util.UUID;
import org.json.JSONArray;
import org.json.JSONObject;

public final class MainActivity extends Activity implements SensorEventListener {
    private SensorManager manager;
    private Classifier model;
    private Recording recording;
    private TextView status;
    private EditText participant, session;
    private Spinner purpose, label;
    private boolean pocketMode;
    private Spinner pocketSide, phoneTop, screenFace;
    private Button start, stop, replay, export;
    private File recordings, selected;

    private File quickResult, activeDir;
    private LinearLayout simple, experiment;
    private TextView simpleStatus;
    private Button simpleMode;
    private boolean inExperiment;
    private String modelError;
    private static final String[] NAMES = {"Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Lying down"};

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        manager = (SensorManager)getSystemService(Context.SENSOR_SERVICE);
        recordings = new File(getFilesDir(), "sessions");
        recordings.mkdirs();
        if (saved != null && saved.getString("export") != null)
            selected = new File(recordings, saved.getString("export"));
        ScrollView scroll = new ScrollView(this);
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        int pad = (int)(20 * getResources().getDisplayMetrics().density);
        panel.setPadding(pad, pad, pad, pad);
        scroll.addView(panel);
        scroll.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
            return insets;
        });
        setContentView(scroll);
        pocketMode = "edu.wsu.harss.orientation".equals(getPackageName());
        if (pocketMode) {
            pocketSide = spinner(panel, "Front pants pocket", new String[]{"Unspecified", "Left", "Right"});
            phoneTop = spinner(panel, "Phone top", new String[]{"Unspecified", "Up", "Down", "Horizontal"});
            screenFace = spinner(panel, "Screen facing", new String[]{"Unspecified", "Outward", "Inward"});
            if (saved != null) {
                pocketSide.setSelection(saved.getInt("pocketSide"));
                phoneTop.setSelection(saved.getInt("phoneTop"));
                screenFace.setSelection(saved.getInt("screenFace"));
            }
        }
        simple = new LinearLayout(this);
        simple.setOrientation(LinearLayout.VERTICAL);
        panel.addView(simple);
        experiment = new LinearLayout(this);
        experiment.setOrientation(LinearLayout.VERTICAL);
        panel.addView(experiment);
        panel = experiment;
        TextView title = text(panel, "Activity recognition");
        title.setTextSize(26);
        text(panel, pocketMode ? "Use one placement and activity per recording." : "Secure the phone at the waist, top toward head and screen outward. Start and stop during one stable activity.");
        participant = field(panel, "Participant ID", "p01");
        session = field(panel, "Session ID", "");
        label = spinner(panel, "Activity", Classifier.LABELS);
        purpose = spinner(panel, "Session purpose", new String[]{"development", "final_test"});
        start = button(panel, "Start recording", this::start);
        stop = button(panel, "Stop and save", this::finishRecording);
        export = button(panel, "Export a saved session", this::chooseSession);
        replay = button(panel, "Replay six benchmark examples", this::replay);
        simpleMode = button(panel, "Simple mode", () -> showMode(false));
        status = text(panel, "Ready");
        try { model = new Classifier(getAssets().open("cnn.bin")); }
        catch (IOException e) { modelError = e.toString(); status.setText(modelError); }
        if (saved != null && saved.getString("quick") != null) {
            File result = new File(recordings, saved.getString("quick"));
            if (new File(result, "metadata.json").isFile()) quickResult = result;
        }
        showMode(saved != null && saved.getBoolean("experiment"));
    }

    private void showMode(boolean advanced) {
        inExperiment = advanced;
        experiment.setVisibility(advanced ? View.VISIBLE : View.GONE);
        simple.setVisibility(advanced ? View.GONE : View.VISIBLE);
        if (!advanced) renderSimple();
        buttons();
    }

    private void renderSimple() {
        simple.removeAllViews();
        if (recording != null) {
            text(simple, "Current prediction");
            simpleStatus = text(simple, "Collecting motion…");
            simpleStatus.setTextSize(38);
            button(simple, "Stop", this::finishRecording);
            return;
        }
        if (quickResult != null) {
            try {
                showResult(Recording.readMetadata(quickResult));
                return;
            } catch (Exception e) {
                quickResult = null;
                renderSimple();
                simpleStatus.setText(e.toString());
                return;
            }
        }
        text(simple, "Activity recognition").setTextSize(30);
        text(simple, pocketMode ? "Set the pocket and orientation before recording." : "Wear the phone at your waist, top up and screen facing out.");
        primary("Start recognition", this::startQuick).setEnabled(model != null);
        button(simple, "Replay demo", this::replay).setEnabled(model != null);
        button(simple, "Experiment mode", () -> showMode(true));
        simpleStatus = text(simple, modelError == null ? "" : modelError);
    }

    private void showResult(JSONObject meta) throws Exception {
        text(simple, "Recording saved").setTextSize(30);
        double seconds = (meta.getLong("stable_end_ns") - meta.getLong("stable_start_ns")) / 1e9;
        text(simple, String.format(Locale.getDefault(), "%.1f seconds · %d prediction windows",
                seconds, meta.getInt("windows")));
        JSONArray counts = meta.getJSONArray("prediction_counts");
        for (int i = 0; i < NAMES.length; i++) {
            int count = counts.getInt(i);
            if (count > 0) text(simple, NAMES[i] + "   " + count);
        }
        String actual = meta.isNull("activity_id") ? "Unlabeled" : NAMES[meta.getInt("activity_id") - 1];
        text(simple, "Actual activity: " + actual);
        primary("Test again", this::startQuick);
        button(simple, "Label activity (optional)", this::chooseLabel);
        button(simple, "Export recording", () -> exportSession(quickResult));
        button(simple, "Done", () -> { quickResult = null; renderSimple(); });
        simpleStatus = text(simple, "");
    }

    private Button primary(String name, Runnable action) {
        Button view = button(simple, name, action);
        view.setTextSize(20);
        view.setMinHeight((int)(64 * getResources().getDisplayMetrics().density));
        return view;
    }

    private void startQuick() {
        begin("quick-" + UUID.randomUUID(), "anonymous", "quick_check", 0);
    }

    private void chooseLabel() {
        String[] options = Arrays.copyOf(NAMES, NAMES.length + 1);
        options[NAMES.length] = "Mixed or unknown (unlabeled)";
        new AlertDialog.Builder(this).setTitle("Which activity did you do for the entire recording?")
            .setItems(options, (dialog, index) -> {
                try {
                    Recording.labelQuickCheck(quickResult, index == NAMES.length ? 0 : index + 1);
                    renderSimple();
                } catch (Exception e) { simpleStatus.setText(e.toString()); }
            }).setNegativeButton("Cancel", null).show();
    }

    private TextView message() { return inExperiment ? status : simpleStatus; }

    private TextView text(LinearLayout parent, String value) {
        TextView view = new TextView(this); view.setText(value); parent.addView(view); return view;
    }
    private EditText field(LinearLayout parent, String name, String value) {
        text(parent, name);
        EditText view = new EditText(this); view.setSingleLine(true); view.setText(value);
        parent.addView(view); return view;
    }
    private Spinner spinner(LinearLayout parent, String name, String[] items) {
        text(parent, name);
        Spinner view = new Spinner(this);
        view.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items));
        parent.addView(view); return view;
    }
    private Button button(LinearLayout parent, String name, Runnable action) {
        Button view = new Button(this); view.setText(name); view.setOnClickListener(v -> action.run());
        parent.addView(view); return view;
    }
    private void buttons() {
        boolean idle = recording == null;
        if (pocketMode) {
            pocketSide.setEnabled(idle);
            phoneTop.setEnabled(idle);
            screenFace.setEnabled(idle);
        }
        start.setEnabled(idle && model != null); stop.setEnabled(!idle); replay.setEnabled(idle && model != null);
        export.setEnabled(idle); participant.setEnabled(idle); session.setEnabled(idle);
        label.setEnabled(idle); purpose.setEnabled(idle); simpleMode.setEnabled(idle);
    }
    private void start() {
        String id = session.getText().toString().trim(), person = participant.getText().toString().trim();
        if (!id.matches("[A-Za-z0-9][A-Za-z0-9_-]{0,63}") || !person.matches("[A-Za-z0-9][A-Za-z0-9_-]{0,63}")) {
            status.setText("Enter anonymous participant and session IDs using letters, digits, hyphens or underscores."); return;
        }
        begin(id, person, purpose.getSelectedItem().toString(), label.getSelectedItemPosition() + 1);
    }

    private void begin(String id, String person, String role, int activity) {
        if (recording != null) return;
        Sensor a = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        Sensor g = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if (a == null || g == null) { message().setText("Live capture requires an accelerometer and gyroscope."); return; }
        try {
            activeDir = new File(recordings, id);
            recording = new Recording(activeDir, person, role, activity, model,
                    pocketMode ? pocketSide.getSelectedItem().toString().toLowerCase(Locale.ROOT) : null,
                    pocketMode ? phoneTop.getSelectedItem().toString().toLowerCase(Locale.ROOT) : null,
                    pocketMode ? screenFace.getSelectedItem().toString().toLowerCase(Locale.ROOT) : null);
            if (!manager.registerListener(this, a, 20000) || !manager.registerListener(this, g, 20000))
                throw new IOException("Could not register both sensors");
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            if (inExperiment) status.setText("Recording - waiting for a complete window");
            else { quickResult = null; renderSimple(); }
            buttons();
        } catch (Exception error) { abort(error); }
    }
    private void abort(Exception error) {
        manager.unregisterListener(this);
        if (recording != null) try { recording.close(); } catch (IOException ignored) {}
        recording = null;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (!inExperiment) renderSimple();
        message().setText(error.getMessage()); buttons();
    }
    private void finishRecording() {
        if (recording == null) return;
        manager.unregisterListener(this);
        String errorMessage = null;
        try {
            recording.finish();
            if (inExperiment) status.setText("Session saved. Use Export to save a ZIP.");
            else quickResult = activeDir;
        } catch (Exception error) { errorMessage = error.toString(); }
        recording = null;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        buttons();
        if (!inExperiment) renderSimple();
        if (errorMessage != null) message().setText(errorMessage);
    }
    @Override public void onSensorChanged(SensorEvent e) {
        if (recording == null) return;
        try {
            recording.accept(e);
            if (inExperiment) {
                if (!recording.prediction.contentEquals(status.getText())) status.setText(recording.prediction);
            } else if (recording.latestClass >= 0) {
                String name = NAMES[recording.latestClass];
                if (!name.contentEquals(simpleStatus.getText())) simpleStatus.setText(name);
            }
        } catch (Exception error) { abort(error); }
    }
    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}
    @Override protected void onPause() { finishRecording(); super.onPause(); }
    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (pocketMode) {
            out.putInt("pocketSide", pocketSide.getSelectedItemPosition());
            out.putInt("phoneTop", phoneTop.getSelectedItemPosition());
            out.putInt("screenFace", screenFace.getSelectedItemPosition());
        }
        out.putBoolean("experiment", inExperiment);
        if (quickResult != null) out.putString("quick", quickResult.getName());
        if (selected != null) out.putString("export", selected.getName());
    }
    private void replay() {
        try { message().setText(Replay.run(model, getAssets().open("replay.csv"))); }
        catch (Exception error) { message().setText(error.toString()); }
    }
    private void chooseSession() {
        String[] ids = recordings.list((dir, name) -> new File(new File(dir, name), "metadata.json").isFile());
        if (ids == null || ids.length == 0) { status.setText("No completed sessions yet."); return; }
        Arrays.sort(ids);
        new AlertDialog.Builder(this).setTitle("Export session").setItems(ids, (dialog, index) ->
            exportSession(new File(recordings, ids[index]))).show();
    }

    private void exportSession(File directory) {
        selected = directory;
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/zip")
            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, selected.getName() + ".zip");
        startActivityForResult(intent, 1);
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != 1 || result != RESULT_OK || data == null || data.getData() == null || selected == null) return;
        try (OutputStream out = getContentResolver().openOutputStream(data.getData(), "wt")) {
            if (out == null) throw new IOException("Could not open destination");
            Recording.export(selected, out); message().setText("Exported " + selected.getName());
        } catch (IOException e) { message().setText(e.toString()); }
    }
}
