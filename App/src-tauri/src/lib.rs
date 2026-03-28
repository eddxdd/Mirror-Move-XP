use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::Manager;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

struct EngineState {
  child: Mutex<Option<Child>>,
}

#[derive(Clone, Serialize)]
struct RuntimeLog {
  level: String,
  message: String,
  ts_unix_ms: u128,
}

struct RuntimeLogState {
  lines: Mutex<VecDeque<RuntimeLog>>,
  file_path: PathBuf,
}

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn apply_background_flags(cmd: &mut Command) {
  #[cfg(windows)]
  {
    cmd.creation_flags(CREATE_NO_WINDOW);
  }
}

fn now_unix_ms() -> u128 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map(|d| d.as_millis())
    .unwrap_or(0)
}

fn push_runtime_log(state: &RuntimeLogState, level: &str, message: &str) {
  let entry = RuntimeLog {
    level: level.to_string(),
    message: message.to_string(),
    ts_unix_ms: now_unix_ms(),
  };
  if let Ok(mut queue) = state.lines.lock() {
    queue.push_back(entry.clone());
    while queue.len() > 500 {
      let _ = queue.pop_front();
    }
  }

  // Persist logs so users can inspect failures outside the app UI.
  if let Ok(mut file) = OpenOptions::new()
    .create(true)
    .append(true)
    .open(&state.file_path)
  {
    let _ = writeln!(file, "[{}] {} {}", entry.ts_unix_ms, entry.level, entry.message);
  }
}

#[tauri::command]
fn engine_url() -> String {
  // Keep the backend address centralized for UI/native calls.
  "http://127.0.0.1:8765".to_string()
}

#[tauri::command]
fn get_runtime_logs(state: tauri::State<RuntimeLogState>) -> Vec<RuntimeLog> {
  if let Ok(queue) = state.lines.lock() {
    return queue.iter().cloned().collect();
  }
  Vec::new()
}

#[tauri::command]
fn get_runtime_log_file_path(state: tauri::State<RuntimeLogState>) -> String {
  state.file_path.to_string_lossy().to_string()
}

#[tauri::command]
fn clear_runtime_logs(state: tauri::State<RuntimeLogState>) -> Result<(), String> {
  if let Ok(mut queue) = state.lines.lock() {
    queue.clear();
  }
  fs::write(&state.file_path, "").map_err(|err| format!("Failed to clear runtime log file: {err}"))
}

fn resolve_engine_entry() -> Option<PathBuf> {
  // Portable install: exe next to `engine/run_engine.py`.
  if let Ok(exe) = std::env::current_exe() {
    if let Some(dir) = exe.parent() {
      for rel in ["engine/run_engine.py", "Engine/run_engine.py"] {
        let candidate = dir.join(rel);
        if candidate.exists() {
          return Some(candidate);
        }
      }
    }
  }
  // Try common dev/build paths to find the Python engine entry file.
  let cwd = std::env::current_dir().ok()?;
  let rels = [
    "../engine/run_engine.py",
    "../../engine/run_engine.py",
    "engine/run_engine.py",
    "../Engine/run_engine.py",
    "../../Engine/run_engine.py",
    "Engine/run_engine.py",
    "../../../engine/run_engine.py",
    "../../../Engine/run_engine.py",
  ];
  for rel in rels {
    let candidate = cwd.join(rel);
    if candidate.exists() {
      return Some(candidate);
    }
  }
  None
}

/// Bundled layout next to `engine/`: `Graphics/{Autotiles,Tilesets,Screenshots}`, `Exports`, optional `Data/Tilesets.rxdata`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WorkspacePaths {
  workspace_root: String,
  graphics_autotiles: String,
  graphics_tilesets: String,
  graphics_screenshots: String,
  export_dir: String,
  /// Path to `Data/Tilesets.rxdata` when the file exists (for autotile order).
  tilesets_rxdata: String,
  /// Always `.../Data/Tilesets.rxdata` — for placeholders even if missing.
  tilesets_rxdata_suggested: String,
}

#[tauri::command]
fn get_workspace_paths() -> Result<WorkspacePaths, String> {
  let script = resolve_engine_entry().ok_or_else(|| {
    "Could not find engine/run_engine.py. Run the app from the Mirror Move XP folder.".to_string()
  })?;
  let engine_dir = script
    .parent()
    .ok_or_else(|| "Invalid engine path.".to_string())?;
  let root = engine_dir
    .parent()
    .ok_or_else(|| "Invalid engine path.".to_string())?;

  let graphics = root.join("Graphics");
  let autotiles = graphics.join("Autotiles");
  let tilesets_gfx = graphics.join("Tilesets");
  let screenshots = graphics.join("Screenshots");
  let export_dir = root.join("Exports");
  let data_dir = root.join("Data");
  let rx_suggested = data_dir.join("Tilesets.rxdata");

  let _ = fs::create_dir_all(&autotiles);
  let _ = fs::create_dir_all(&tilesets_gfx);
  let _ = fs::create_dir_all(&screenshots);
  let _ = fs::create_dir_all(&export_dir);
  let _ = fs::create_dir_all(&data_dir);

  let rx_str = rx_suggested.to_string_lossy().to_string();
  Ok(WorkspacePaths {
    workspace_root: root.to_string_lossy().to_string(),
    graphics_autotiles: autotiles.to_string_lossy().to_string(),
    graphics_tilesets: tilesets_gfx.to_string_lossy().to_string(),
    graphics_screenshots: screenshots.to_string_lossy().to_string(),
    export_dir: export_dir.to_string_lossy().to_string(),
    tilesets_rxdata: if rx_suggested.exists() {
      rx_str.clone()
    } else {
      String::new()
    },
    tilesets_rxdata_suggested: rx_str,
  })
}

fn run_command_capture(mut cmd: Command) -> Result<Output, String> {
  // Prevent popup console windows for helper commands on Windows.
  apply_background_flags(&mut cmd);
  cmd
    .output()
    .map_err(|err| format!("Command failed to execute: {err}"))
}

fn ensure_engine_dependencies(runtime_logs: &RuntimeLogState) -> Result<(), String> {
  let script =
    resolve_engine_entry().ok_or_else(|| "Could not find engine/run_engine.py".to_string())?;
  let engine_dir = script
    .parent()
    .ok_or_else(|| "Engine entry has no parent directory".to_string())?;
  let requirements_path = engine_dir.join("requirements.txt");

  push_runtime_log(
    runtime_logs,
    "info",
    "Checking Python dependencies for engine startup.",
  );
  let mut check_cmd = Command::new("python");
  check_cmd
    .arg("-c")
    .arg("import fastapi, cv2, numba")
    .current_dir(engine_dir)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
  let check_output = run_command_capture(check_cmd)?;
  if check_output.status.success() {
    push_runtime_log(
      runtime_logs,
      "success",
      "Python dependencies already installed.",
    );
    return Ok(());
  }
  let check_stderr = String::from_utf8_lossy(&check_output.stderr).to_string();
  push_runtime_log(
    runtime_logs,
    "info",
    &format!("Dependency check failed, attempting install: {check_stderr}"),
  );

  push_runtime_log(
    runtime_logs,
    "info",
    "Installing missing Python dependencies from requirements.txt...",
  );
  let mut install_cmd = Command::new("python");
  install_cmd
    .arg("-m")
    .arg("pip")
    .arg("install")
    .arg("-r")
    .arg(requirements_path)
    .current_dir(engine_dir)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
  let output = run_command_capture(install_cmd)?;
  if output.status.success() {
    push_runtime_log(runtime_logs, "success", "Python dependencies installed.");
    Ok(())
  } else {
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    Err(format!("Dependency install failed: {}", stderr))
  }
}

fn spawn_engine() -> Result<Child, String> {
  // Start local engine silently; UI talks to it over localhost.
  let script =
    resolve_engine_entry().ok_or_else(|| "Could not find engine/run_engine.py".to_string())?;
  let script_dir = script
    .parent()
    .ok_or_else(|| "Engine entry has no parent directory".to_string())?
    .to_path_buf();
  let mut cmd = Command::new("python");
  cmd
    .arg(script)
    .current_dir(script_dir)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
  // Keep backend fully in background (no extra terminal window).
  apply_background_flags(&mut cmd);
  cmd.spawn()
    .map_err(|err| format!("Failed to start python engine: {err}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
  let log_file_path = std::env::temp_dir().join("mirror_move_xp_runtime.log");

  tauri::Builder::default()
    .plugin(tauri_plugin_dialog::init())
    .manage(EngineState {
      child: Mutex::new(None),
    })
    .manage(RuntimeLogState {
      lines: Mutex::new(VecDeque::new()),
      file_path: log_file_path,
    })
    .invoke_handler(tauri::generate_handler![
      engine_url,
      get_workspace_paths,
      get_runtime_logs,
      get_runtime_log_file_path,
      clear_runtime_logs
    ])
    .setup(|app| {
      let runtime_logs = app.state::<RuntimeLogState>();
      push_runtime_log(
        &runtime_logs,
        "info",
        "Mirror Move XP starting. Attempting to launch engine.",
      );
      if let Err(err) = ensure_engine_dependencies(&runtime_logs) {
        push_runtime_log(&runtime_logs, "error", &err);
      }

      // Boot backend process with the desktop app.
      match spawn_engine() {
        Ok(mut child) => {
          // Pipe Python stdout/stderr into runtime log buffer.
          if let Some(stdout) = child.stdout.take() {
            let log_state = app.state::<RuntimeLogState>().inner().file_path.clone();
            thread::spawn(move || {
              let reader = BufReader::new(stdout);
              for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&log_state)
                {
                  let _ = writeln!(file, "[{}] info {}", now_unix_ms(), line);
                }
              }
            });
          }
          if let Some(stderr) = child.stderr.take() {
            let log_state = app.state::<RuntimeLogState>().inner().file_path.clone();
            thread::spawn(move || {
              let reader = BufReader::new(stderr);
              for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&log_state)
                {
                  let _ = writeln!(file, "[{}] error {}", now_unix_ms(), line);
                }
              }
            });
          }
          push_runtime_log(&runtime_logs, "success", "Python engine process started.");
          {
            let state = app.state::<EngineState>();
            if let Ok(mut slot) = state.child.lock() {
              *slot = Some(child);
            };
          }
        }
        Err(err) => {
          push_runtime_log(&runtime_logs, "error", &err);
        }
      }

      if cfg!(debug_assertions) {
        app.handle().plugin(
          tauri_plugin_log::Builder::default()
            .level(log::LevelFilter::Info)
            .build(),
        )?;
      }
      Ok(())
    })
    .on_window_event(|window, event| {
      if let tauri::WindowEvent::Destroyed = event {
        // Cleanup backend process when app window closes.
        let app = window.app_handle();
        let runtime_logs = app.state::<RuntimeLogState>();
        {
          let state = app.state::<EngineState>();
          if let Ok(mut child_slot) = state.child.lock() {
            if let Some(mut child) = child_slot.take() {
              let _ = child.kill();
              push_runtime_log(&runtime_logs, "info", "Engine process stopped.");
            }
          };
        }
      }
    })
    .run(tauri::generate_context!())
    .expect("error while running tauri application");
}
