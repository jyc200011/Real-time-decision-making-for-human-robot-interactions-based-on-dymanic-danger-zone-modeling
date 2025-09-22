import mujoco as mj
import numpy as np
import time
from SIPlib import myRobot, humn2SIP, q2data, data2q, numik, trnparam, addrobot2scene, DepthvsForce
import pickle
from scipy.interpolate import CubicSpline
import scipy.io
import matplotlib.pyplot as plt

simend = 2  # simulation time in seconds
simfreq = 50  # controller frequency in Hz
foot_size = np.array([0.050, 0.040])  # [length, width] in meters
SIPwalk = True

speed_sweep = [0.10, 0.15, 0.20]  # desired forward COM speeds (m/s)
show_viewer_speed = 0.1  # set to a speed from speed_sweep to watch that run

save_results_to_mat = False  # toggle per-speed MATLAB dumps

xml_path = r"D:\master_thesis\walking\SIP2HumnWalking-main\SIP2HumnWalking-main\kondo\scene_Plane.xml"
robotpath = r"D:\master_thesis\walking\SIP2HumnWalking-main\SIP2HumnWalking-main\kondo\kondo_khr3hv-safety.xml"
xml_str = addrobot2scene(xml_path, robotpath)

def run_single_speed(initial_speed: float, use_viewer: bool = False):
    """Prepare the model, run one simulation, and collect radius histories."""
    model = mj.MjModel.from_xml_string(xml_str)
    data = mj.MjData(model)
    model.opt.timestep = 0.00005

    humn = myRobot(ub_jnts=np.arange(18, model.nv),
                   left_legjnts=np.arange(6, 12),
                   right_legjnts=np.arange(12, 18),
                   foot_size=foot_size,
                   vel=initial_speed)

    humn.mj2humn(model, data)

    q0 = data2q(data)
    q0[[2, 9, 10, 15, 16]] = [0.95 * q0[2], 0.5, -0.5, 0.5, -0.5]

    humn.o_left[0] = 0.0
    humn.o_left[2] = -model.geom_solimp[0][2] / 2
    humn.o_right[0] = 0.0
    humn.o_right[2] = -0.0

    humn.r_com[0] = -0.0
    humn.r_com[1] = (0 + humn.o_left[1]) / 3
    humn.r_com[2] = 0.8 * humn.r_com[2]

    data.qvel[:] = 0.0
    data.qvel[0] = initial_speed

    q = numik(model, data, q0, 1, humn.r_com, humn.o_left, humn.o_right, humn.ub_jnts, 0)
    data = q2data(data, q)
    q0 = q.copy()

    humn.mj2humn(model, data)

    humn.xlimft = 0.5
    humn.ylimft = abs(humn.o_left[1] - humn.o_right[1])
    humn.spno = 1
    humn.Stlr = np.array([1, 0])
    humn.zSw = 0.02
    humn.sspbydsp = 2
    humn.Tsip = 0

    humn.plno = 0
    humn.zpln = 0

    zeta1 = 7.75
    nocp = 4
    trn = trnparam(nocp, zeta1, humn.zpln)
    trn.mjparam(model)

    for nocp1 in np.arange(nocp, 0, -1 / 10):
        trn1 = trnparam(nocp1, zeta1, humn.zpln)
        trn1.mjparam(model)

        i = 0
        while model.geom_bodyid[i] == 0:
            model.geom_solimp[i] = trn1.solimp[i]
            model.geom_solref[i] = trn1.solref[i]
            i += 1

        if abs(DepthvsForce(model, data, 0)) < (model.geom_solimp[0][2] / 2):
            print(f"nocp = {nocp1:.2f}")
            print('stiffness =', model.geom_solref[0][0], 'damping =', model.geom_solref[0][1], ', ...wait for 2 sec')
            print('Des vs Act Deformation is:', (model.geom_solimp[0][2] / 2), DepthvsForce(model, data, 1))
            break

    time.sleep(2)

    sip = humn2SIP(humn, trn, model, data)

    if SIPwalk:
        sipdata, ftplac = sip.siptraj(simend, simfreq, 0)
        try:
            with open('siptraj.pkl', 'rb') as f:
                sipdata, ftplac = pickle.load(f)
        except FileNotFoundError:
            pass
        humn.sip2humn(sipdata, ftplac)
    else:
        humn.lipm2humn(1 / 1000, simend, 50, 1)

    ttraj = np.arange(0, simend, 1 / 1000)
    qtraj = humn.cart2joint(model, data, ttraj, 0)
    humn.qspl = [CubicSpline(ttraj, qtraj[:, i], bc_type='clamped') for i in range(model.nv)]

    data = q2data(data, q0)

    humn.mjfc(model, data)

    Kp = np.zeros(model.nu)
    Kv = np.zeros(model.nu)
    Kp[0:12] = 7
    Kv[0:12] = 0.5
    Kp[12:] = 1
    Kv[12:] = 0.05

    humn.init_controller(Kp, Kv, 0 * Kp)

    humn.COMctrl = 0
    humn.ZMPctrl = -0.0
    humn.AMctrl = 0
    humn.FWctrl = 0
    humn.ftctrl = 0

    DesData, ActData, left_leg_envelopes, left_arm_envelopes = humn.sim(
        model, data, trn, simfreq, simend, use_viewer=use_viewer
    )

    return {
        "DesData": DesData,
        "ActData": ActData,
        "left_leg_envelope_history": left_leg_envelopes,
        "left_arm_envelope_history": left_arm_envelopes
    }

def main():
    results = {}

    for speed in speed_sweep:
        print(f"\n=== Running simulation at {speed:.2f} m/s ===")
        use_viewer = show_viewer_speed is not None and abs(speed - show_viewer_speed) < 1e-6
        res = run_single_speed(speed, use_viewer=use_viewer)
        results[speed] = res

        if save_results_to_mat:
            scipy.io.savemat(
                f"myPyData_{speed:.2f}.mat",
                {
                    "DesData": np.array(res["DesData"], dtype=object),
                    "ActData": np.array(res["ActData"], dtype=object)
                }
            )

    if not results:
        print('No simulation results to plot.')
        return

    colors = plt.cm.viridis(np.linspace(0, 1, len(results))) if len(results) > 1 else ['C0']

    fig_axis, ax_axis = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_axis.suptitle('Axis length vs time')
    ax_axis[0].set_ylabel('Leg axis length (m)')
    ax_axis[1].set_ylabel('Arm axis length (m)')
    ax_axis[1].set_xlabel('Time (s)')

    fig_axis_rate, ax_axis_rate = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_axis_rate.suptitle('Axis length rates')
    ax_axis_rate[0].set_ylabel('Leg axis rate (m/s)')
    ax_axis_rate[1].set_ylabel('Arm axis rate (m/s)')
    ax_axis_rate[1].set_xlabel('Time (s)')

    fig_endpoints, ax_endpoints = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_endpoints.suptitle('Endpoint radii vs time')
    ax_endpoints[0].set_ylabel('Leg radius (m)')
    ax_endpoints[1].set_ylabel('Arm radius (m)')
    ax_endpoints[1].set_xlabel('Time (s)')

    fig_endpoint_rate, ax_endpoint_rate = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_endpoint_rate.suptitle('Endpoint radius rates')
    ax_endpoint_rate[0].set_ylabel('Leg radius rate (m/s)')
    ax_endpoint_rate[1].set_ylabel('Arm radius rate (m/s)')
    ax_endpoint_rate[1].set_xlabel('Time (s)')

    fig_snap, ax_snap = plt.subplots(1, 2, figsize=(10, 5))
    ax_snap_leg, ax_snap_arm = ax_snap
    ax_snap_leg.set_title('Leg envelope radius profiles')
    ax_snap_arm.set_title('Arm envelope radius profiles')
    ax_snap_leg.set_aspect('auto')
    ax_snap_arm.set_aspect('auto')
    ax_snap_leg.set_xlabel('Axis position along segment (m)')
    ax_snap_leg.set_ylabel('Radius (m)')
    ax_snap_arm.set_xlabel('Axis position along segment (m)')
    ax_snap_arm.set_ylabel('Radius (m)')




    summary_rows = []

    def envelope_profile_points(env):
        centers = env.get('samples', {}).get('centers', [])
        radii = env.get('samples', {}).get('radii', [])
        o_a = np.array(env.get('o_a', [0.0, 0.0, 0.0]), dtype=float)
        o_b = np.array(env.get('o_b', [0.0, 0.0, 0.0]), dtype=float)
        axis_vec = o_b - o_a
        axis_len = float(np.linalg.norm(axis_vec))
        half_len = float(env.get('half_length', 0.0))
    
        if axis_len > 1e-9:
            axis_dir = axis_vec / axis_len
        else:
            axis_dir = np.array([0.0, 0.0, 1.0], dtype=float)
    
        midpoint = 0.5 * (o_a + o_b)
        z_vals = []
        r_vals = []
    
        for center, radius in zip(centers, radii):
            if radius is None:
                continue
            center = np.array(center, dtype=float)
            z_vals.append(float(np.dot(center - midpoint, axis_dir)))
            r_vals.append(float(radius))
    
        if not z_vals:
            if half_len > 0:
                z_vals = [-half_len, half_len]
                r_vals = [float(env.get('R_a', env.get('R_max', 0.0))), float(env.get('R_b', env.get('R_max', 0.0)))]
            else:
                return np.array([0.0], dtype=float), np.array([float(env.get('R_max', 0.0))], dtype=float)
        else:
            z_vals.extend([-half_len, half_len])
            r_vals.extend([float(env.get('R_a', r_vals[0])), float(env.get('R_b', r_vals[-1]))])
    
        order = np.argsort(z_vals)
        z_sorted = np.array(z_vals, dtype=float)[order]
        r_sorted = np.array(r_vals, dtype=float)[order]
        return z_sorted, r_sorted
    
    def plot_envelope_profile(ax, env, color, label=None):
        z_vals, r_vals = envelope_profile_points(env)
        if z_vals.size == 0:
            return
        ax.plot(z_vals, r_vals, color=color, label=label)
        ax.plot(z_vals, -r_vals, color=color, alpha=0.7)
        ax.fill_between(z_vals, r_vals, -r_vals, color=color, alpha=0.15)
    
    
    for color, (speed, res) in zip(colors, sorted(results.items())):
        times = np.array([entry[0] for entry in res['ActData']], dtype=float)

        raw_leg_envs = list(res.get('left_leg_envelope_history', res.get('left_leg_radius_history', [])))
        raw_arm_envs = list(res.get('left_arm_envelope_history', res.get('left_arm_radius_history', [])))

        leg_envs = []
        for entry in raw_leg_envs:
            if isinstance(entry, dict) and 'R_max' in entry and 'half_length' in entry:
                leg_envs.append(entry)
            else:
                arr = np.array(entry, dtype=float).flatten()
                if arr.size == 0:
                    continue
                R_max_val = float(arr[0])
                half_val = float(arr[1]) if arr.size > 1 else R_max_val
                leg_envs.append({
                    'R_max': R_max_val,
                    'R_a': R_max_val,
                    'R_b': R_max_val,
                    'o_a': [0.0, 0.0, 0.0],
                    'o_b': [0.0, 0.0, 0.0],
                    'samples': {'centers': [], 'radii': [R_max_val]}
                })

        arm_envs = []
        for entry in raw_arm_envs:
            if isinstance(entry, dict) and 'R_max' in entry and 'half_length' in entry:
                arm_envs.append(entry)
            else:
                arr = np.array(entry, dtype=float).flatten()
                if arr.size == 0:
                    continue
                R_max_val = float(arr[0])
                half_val = float(arr[1]) if arr.size > 1 else R_max_val
                arm_envs.append({
                    'R_max': R_max_val,
                    'R_a': R_max_val,
                    'R_b': R_max_val,
                    'o_a': [0.0, 0.0, 0.0],
                    'o_b': [0.0, 0.0, 0.0],
                    'samples': {'centers': [], 'radii': [R_max_val]}
                })

        min_len = min(len(times), len(leg_envs), len(arm_envs))
        if min_len == 0:
            print(f"Warning: empty data for speed {speed:.2f} m/s")
            continue

        times = times[:min_len]
        leg_envs = leg_envs[:min_len]
        arm_envs = arm_envs[:min_len]

        def env_array(envs, key):
            return np.array([env[key] for env in envs], dtype=float)

        leg_Rmax = env_array(leg_envs, 'R_max')
        leg_half = env_array(leg_envs, 'half_length')
        leg_Ra = env_array(leg_envs, 'R_a')
        leg_Rb = env_array(leg_envs, 'R_b')

        arm_Rmax = env_array(arm_envs, 'R_max')
        arm_half = env_array(arm_envs, 'half_length')
        arm_Ra = env_array(arm_envs, 'R_a')
        arm_Rb = env_array(arm_envs, 'R_b')

        leg_axis_len = 2.0 * leg_half
        arm_axis_len = 2.0 * arm_half

        leg_rate_Rmax = np.gradient(leg_Rmax, times, edge_order=2) if len(times) > 1 else np.zeros_like(leg_Rmax)
        leg_rate_half = np.gradient(leg_half, times, edge_order=2) if len(times) > 1 else np.zeros_like(leg_half)
        arm_rate_Rmax = np.gradient(arm_Rmax, times, edge_order=2) if len(times) > 1 else np.zeros_like(arm_Rmax)
        arm_rate_half = np.gradient(arm_half, times, edge_order=2) if len(times) > 1 else np.zeros_like(arm_half)

        leg_rate_axis = 2.0 * leg_rate_half
        arm_rate_axis = 2.0 * arm_rate_half

        leg_rate_Ra = np.gradient(leg_Ra, times, edge_order=2) if len(times) > 1 else np.zeros_like(leg_Ra)
        leg_rate_Rb = np.gradient(leg_Rb, times, edge_order=2) if len(times) > 1 else np.zeros_like(leg_Rb)
        arm_rate_Ra = np.gradient(arm_Ra, times, edge_order=2) if len(times) > 1 else np.zeros_like(arm_Ra)
        arm_rate_Rb = np.gradient(arm_Rb, times, edge_order=2) if len(times) > 1 else np.zeros_like(arm_Rb)

        res['times'] = times
        res['left_leg_envelope_history'] = leg_envs
        res['left_arm_envelope_history'] = arm_envs
        res['left_leg_axis_length'] = leg_axis_len
        res['left_arm_axis_length'] = arm_axis_len
        res['left_leg_radius_history'] = np.column_stack([leg_Rmax, leg_half])
        res['left_arm_radius_history'] = np.column_stack([arm_Rmax, arm_half])
        res['left_leg_axis_rate'] = leg_rate_axis
        res['left_arm_axis_rate'] = arm_rate_axis
        res['left_leg_rate'] = np.column_stack([leg_rate_Rmax, leg_rate_half])
        res['left_arm_rate'] = np.column_stack([arm_rate_Rmax, arm_rate_half])
        res['left_leg_end_radii'] = np.column_stack([leg_Ra, leg_Rb])
        res['left_arm_end_radii'] = np.column_stack([arm_Ra, arm_Rb])
        res['left_leg_end_radius_rate'] = np.column_stack([leg_rate_Ra, leg_rate_Rb])
        res['left_arm_end_radius_rate'] = np.column_stack([arm_rate_Ra, arm_rate_Rb])

        label = f"{speed:.2f} m/s"
        ax_axis[0].plot(times, leg_axis_len, linestyle='-', color=color, label=label)
        ax_axis[1].plot(times, arm_axis_len, linestyle='-', color=color, label=label)

        ax_axis_rate[0].plot(times, leg_rate_axis, linestyle='-', color=color, label=label)
        ax_axis_rate[1].plot(times, arm_rate_axis, linestyle='-', color=color, label=label)

        ax_endpoints[0].plot(times, leg_Ra, linestyle='-', color=color, label=f"{speed:.2f} m/s R_a")
        ax_endpoints[0].plot(times, leg_Rb, linestyle='--', color=color, label=f"{speed:.2f} m/s R_b")
        ax_endpoints[0].plot(times, leg_Rmax, linestyle=':', color=color, alpha=0.8, label=f"{speed:.2f} m/s R_max")
        ax_endpoints[1].plot(times, arm_Ra, linestyle='-', color=color, label=f"{speed:.2f} m/s R_a")
        ax_endpoints[1].plot(times, arm_Rb, linestyle='--', color=color, label=f"{speed:.2f} m/s R_b")
        ax_endpoints[1].plot(times, arm_Rmax, linestyle=':', color=color, alpha=0.8, label=f"{speed:.2f} m/s R_max")

        ax_endpoint_rate[0].plot(times, leg_rate_Ra, linestyle='-', color=color, label=f"{speed:.2f} m/s dR_a/dt")
        ax_endpoint_rate[0].plot(times, leg_rate_Rb, linestyle='--', color=color, label=f"{speed:.2f} m/s dR_b/dt")
        ax_endpoint_rate[0].plot(times, leg_rate_Rmax, linestyle=':', color=color, alpha=0.8, label=f"{speed:.2f} m/s dR_max/dt")
        ax_endpoint_rate[1].plot(times, arm_rate_Ra, linestyle='-', color=color, label=f"{speed:.2f} m/s dR_a/dt")
        ax_endpoint_rate[1].plot(times, arm_rate_Rb, linestyle='--', color=color, label=f"{speed:.2f} m/s dR_b/dt")
        ax_endpoint_rate[1].plot(times, arm_rate_Rmax, linestyle=':', color=color, alpha=0.8, label=f"{speed:.2f} m/s dR_max/dt")

        snapshot_times = np.linspace(times[0], times[-1], num=min(5, len(times)))
        for idx, snap_t in enumerate(snapshot_times):
            snap_idx = np.searchsorted(times, snap_t)
            snap_idx = min(snap_idx, len(times) - 1)
            leg_label = f"{speed:.2f} m/s" if idx == 0 else None
            arm_label = f"{speed:.2f} m/s" if idx == 0 else None
            plot_envelope_profile(ax_snap_leg, leg_envs[snap_idx], color, leg_label)
            plot_envelope_profile(ax_snap_arm, arm_envs[snap_idx], color, arm_label)

        summary_rows.append({
            'speed': speed,
            'leg': {
                'axis_mean': float(np.mean(leg_axis_len)),
                'axis_max': float(np.max(leg_axis_len)),
                'axis_rate_max': float(np.max(np.abs(leg_rate_axis))) if len(times) > 1 else 0.0,
                'R_max_mean': float(np.mean(leg_Rmax)),
                'R_max_max': float(np.max(leg_Rmax)),
                'R_max_rate_max': float(np.max(np.abs(leg_rate_Rmax))) if len(times) > 1 else 0.0,
                'R_a_mean': float(np.mean(leg_Ra)),
                'R_b_mean': float(np.mean(leg_Rb)),
                'R_a_rate_max': float(np.max(np.abs(leg_rate_Ra))) if len(times) > 1 else 0.0,
                'R_b_rate_max': float(np.max(np.abs(leg_rate_Rb))) if len(times) > 1 else 0.0
            },
            'arm': {
                'axis_mean': float(np.mean(arm_axis_len)),
                'axis_max': float(np.max(arm_axis_len)),
                'axis_rate_max': float(np.max(np.abs(arm_rate_axis))) if len(times) > 1 else 0.0,
                'R_max_mean': float(np.mean(arm_Rmax)),
                'R_max_max': float(np.max(arm_Rmax)),
                'R_max_rate_max': float(np.max(np.abs(arm_rate_Rmax))) if len(times) > 1 else 0.0,
                'R_a_mean': float(np.mean(arm_Ra)),
                'R_b_mean': float(np.mean(arm_Rb)),
                'R_a_rate_max': float(np.max(np.abs(arm_rate_Ra))) if len(times) > 1 else 0.0,
                'R_b_rate_max': float(np.max(np.abs(arm_rate_Rb))) if len(times) > 1 else 0.0
            }
        })




    for ax in ax_axis:
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize='small')
    for ax in ax_axis_rate:
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize='small')
    for ax in ax_endpoints:
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize='small')
    for ax in ax_endpoint_rate:
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize='small')

    ax_snap_leg.grid(True, alpha=0.3)
    ax_snap_arm.grid(True, alpha=0.3)
    ax_snap_leg.legend(loc='upper right', fontsize='small')
    ax_snap_arm.legend(loc='upper right', fontsize='small')

    fig_axis.tight_layout(rect=(0, 0, 1, 0.98))
    fig_axis_rate.tight_layout(rect=(0, 0, 1, 0.98))
    fig_endpoints.tight_layout(rect=(0, 0, 1, 0.98))
    fig_endpoint_rate.tight_layout(rect=(0, 0, 1, 0.98))
    fig_snap.tight_layout(rect=(0, 0, 1, 0.98))
    plt.show()

    print()
    print('Summary statistics (Lacevic danger zones)')
    for row in summary_rows:
        speed = row['speed']
        leg = row['leg']
        arm = row['arm']
        print(
            f"  {speed:.2f} m/s -> "
            f"leg axis mean {leg['axis_mean']:.4f} m (max {leg['axis_max']:.4f} m, |dL_axis/dt| max {leg['axis_rate_max']:.4f} m/s), "
            f"end radii mean [{leg['R_a_mean']:.4f}, {leg['R_b_mean']:.4f}] m (|dR_a/dt| max {leg['R_a_rate_max']:.4f} m/s, |dR_b/dt| max {leg['R_b_rate_max']:.4f} m/s), "
            f"R_max mean {leg['R_max_mean']:.4f} m (max {leg['R_max_max']:.4f} m, |dR_max/dt| max {leg['R_max_rate_max']:.4f} m/s); "
            f"arm axis mean {arm['axis_mean']:.4f} m (max {arm['axis_max']:.4f} m, |dL_axis/dt| max {arm['axis_rate_max']:.4f} m/s), "
            f"end radii mean [{arm['R_a_mean']:.4f}, {arm['R_b_mean']:.4f}] m (|dR_a/dt| max {arm['R_a_rate_max']:.4f} m/s, |dR_b/dt| max {arm['R_b_rate_max']:.4f} m/s), "
            f"R_max mean {arm['R_max_mean']:.4f} m (max {arm['R_max_max']:.4f} m, |dR_max/dt| max {arm['R_max_rate_max']:.4f} m/s)"
        )

if __name__ == '__main__':
    main()
