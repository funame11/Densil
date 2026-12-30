//! 裏側で動いていても、遅くならないようにする。

/// Windows に、このプロセスを省電力の対象にしないよう伝える。
///
/// 操作中のアプリでないプロセスのスレッドは、効率コアに寄せられる。そこは FFN を計算するスレッドが使い続けているので、
/// ツールや JSON の制約を計算するスレッドが、ステップの終わりまで動けず、生成が半分ほどの速さになる。
/// 計算していない間は、どのスレッドも眠っているので、消費電力は増えない。
#[cfg(windows)]
pub fn full() {
    use windows::Win32::System::Threading::*;
    let s = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // 古い Windows では使えない。使えなくても、これまでどおり動く
    // SAFETY: 渡す構造体と、その大きさが合っている。
    let _ = unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const s).cast(),
            size_of_val(&s) as u32,
        )
    };
}

#[cfg(not(windows))]
pub fn full() {}

#[cfg(all(test, windows))]
mod tests {
    use windows::Win32::System::Threading::*;

    #[test]
    fn turns_off_power_throttling() {
        super::full();
        let mut s = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ..Default::default()
        };
        // SAFETY: 渡す構造体と、その大きさが合っている。
        unsafe {
            GetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                (&raw mut s).cast(),
                size_of_val(&s) as u32,
            )
        }
        .unwrap();
        let speed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        assert_eq!((s.ControlMask & speed, s.StateMask & speed), (speed, 0));
    }
}
