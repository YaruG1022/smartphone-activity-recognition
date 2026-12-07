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

public final class MainActivity extends Activity implements SensorEventListener {
    private SensorManager manager;
    private Classifier model;
    private Recording recording;
    private TextView status;
    private EditText participant, session;
    private Spinner purpose, label;
    private Button start, stop, replay, export;
    private File recordings, selected;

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
        TextView title = text(panel, "Activity recognition");
        title.setTextSize(26);
        text(panel, "Secure the phone at the waist, top toward head and screen outward. Start and stop during one stable activity.");
        participant = field(panel, "Participant ID", "p01");
        session = field(panel, "Session ID", "");
        label = spinner(panel, "Activity", Classifier.LABELS);
        purpose = spinner(panel, "Session purpose", new String[]{"development", "final_test"});
        start = button(panel, "Start recording", this::start);
        stop = button(panel, "Stop and save", this::finishRecording);
        export = button(panel, "Export a saved session", this::chooseSession);
        replay = button(panel, "Replay six benchmark examples", this::replay);
        status = text(panel, "Ready");
        try { model = new Classifier(getAssets().open("cnn.bin")); }
        catch (IOException e) { status.setText(e.toString()); }
        buttons();
    }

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
        start.setEnabled(idle && model != null); stop.setEnabled(!idle); replay.setEnabled(idle && model != null);
        export.setEnabled(idle); participant.setEnabled(idle); session.setEnabled(idle);
        label.setEnabled(idle); purpose.setEnabled(idle);
    }
    private void start() {
        String id = session.getText().toString().trim(), person = participant.getText().toString().trim();
        if (!id.matches("[A-Za-z0-9][A-Za-z0-9_-]{0,63}") || !person.matches("[A-Za-z0-9][A-Za-z0-9_-]{0,63}")) {
            status.setText("Enter anonymous participant and session IDs using letters, digits, hyphens or underscores."); return;
        }
        Sensor a = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        Sensor g = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if (a == null || g == null) { status.setText("Live capture requires an accelerometer and gyroscope."); return; }
        try {
            recording = new Recording(new File(recordings, id), person, purpose.getSelectedItem().toString(),
                                      label.getSelectedItemPosition()+1, model);
            if (!manager.registerListener(this, a, 20000) || !manager.registerListener(this, g, 20000))
                throw new IOException("Could not register both sensors");
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            status.setText("Recording · waiting for a complete window"); buttons();
        } catch (Exception error) { abort(error); }
    }
    private void abort(Exception error) {
        manager.unregisterListener(this);
        if (recording != null) try { recording.close(); } catch (IOException ignored) {}
        recording = null;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText(error.getMessage()); buttons();
    }
    private void finishRecording() {
        if (recording == null) return;
        manager.unregisterListener(this);
        try { recording.finish(); status.setText("Session saved. Use Export to save a ZIP."); }
        catch (Exception error) { status.setText(error.getMessage()); }
        recording = null;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); buttons();
    }
    @Override public void onSensorChanged(SensorEvent e) {
        if (recording == null) return;
        try {
            recording.accept(e);
            if (!recording.prediction.contentEquals(status.getText())) status.setText(recording.prediction);
        } catch (Exception error) { abort(error); }
    }
    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}
    @Override protected void onPause() { finishRecording(); super.onPause(); }
    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (selected != null) out.putString("export", selected.getName());
    }
    private void replay() {
        try { status.setText(Replay.run(model, getAssets().open("replay.csv"))); }
        catch (Exception error) { status.setText(error.toString()); }
    }
    private void chooseSession() {
        String[] ids = recordings.list((dir, name) -> new File(new File(dir, name), "metadata.json").isFile());
        if (ids == null || ids.length == 0) { status.setText("No completed sessions yet."); return; }
        Arrays.sort(ids);
        new AlertDialog.Builder(this).setTitle("Export session").setItems(ids, (dialog, index) -> {
            selected = new File(recordings, ids[index]);
            Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/zip")
                .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, ids[index] + ".zip");
            startActivityForResult(intent, 1);
        }).show();
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != 1 || result != RESULT_OK || data == null || data.getData() == null || selected == null) return;
        try (OutputStream out = getContentResolver().openOutputStream(data.getData(), "wt")) {
            if (out == null) throw new IOException("Could not open destination");
            Recording.export(selected, out); status.setText("Exported " + selected.getName());
        } catch (IOException e) { status.setText(e.toString()); }
    }
}
