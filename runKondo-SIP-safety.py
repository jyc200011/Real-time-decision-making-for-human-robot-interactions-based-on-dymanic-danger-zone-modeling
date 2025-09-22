import mujoco as mj
import numpy as np
import time
from SIPlib import myRobot, humn2SIP, q2data, data2q, numik, trnparam, addrobot2scene, DepthvsForce
import pickle
from scipy.interpolate import CubicSpline
import scipy.io
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from typing import Any, Dict, Tuple, Optional

simend = 2.5  # simulation time in seconds
simfreq = 50  # controller frequency in Hz
foot_size = np.array([0.050, 0.040])  # [length, width] in meters
SIPwalk = True

speed_sweep = [0.15]  # desired forward COM speeds (m/s)
show_viewer_speed = 0.15  # set to a speed from speed_sweep to watch that run

save_results_to_mat = False  # toggle per-speed MATLAB dumps

show_viewer_scenario = 'approach'  # scenario key to attach viewer (set to None to disable viewer)

SCENARIO_CONFIGS: Dict[str, Dict[str, Any]] = {
    'static': {
        'label': 'Static human proxy',
        'body_name': 'human_static',
        'geom_name': 'human_static_geom',
        'initial_pos': (1.40, 0.25, 0.80),
        'size': (0.18, 0.14, 0.80),
        'rgba': (0.20, 0.60, 0.80, 0.70),
        'mocap': True,
        'velocity': (0.0, 0.0, 0.0),
        'stop_pos': (1.40, 0.25, 0.80)
    },
    'approach': {
        'label': 'Approaching human proxy',
        'body_name': 'human_dynamic',
        'geom_name': 'human_dynamic_geom',
        'initial_pos': (0.85, 0.12, 0.78),
        'size': (0.12, 0.10, 0.45),
        'rgba': (0.85, 0.35, 0.20, 0.75),
        'mocap': True,
        'velocity': (-0.45, 0.0, 0.0),
        'stop_pos': (-0.05, 0.12, 0.78)
    }
}

INCLUDE_HUMAN_ACTOR = True  # set True to inject the human proxy bodies

ENABLED_SCENARIOS: list[str] = ['approach']  # filter scenarios when human actor is enabled



xml_path = r"D:\master_thesis\walking\SIP2HumnWalking-main\SIP2HumnWalking-main\kondo\scene_Plane.xml"
robotpath = r"D:\master_thesis\walking\SIP2HumnWalking-main\SIP2HumnWalking-main\kondo\kondo_khr3hv-safety.xml"
BASE_SCENE_XML = addrobot2scene(xml_path, robotpath)

def with_human_actor_xml(base_xml: Any, config: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    root = ET.fromstring(base_xml)
    worldbody = root.find('worldbody')
    if worldbody is None:
        raise ValueError('Scene XML missing <worldbody> element')

    body_name = config.get('body_name', 'human_proxy')
    for existing in list(worldbody.findall('body')):
        if existing.get('name') == body_name:
            worldbody.remove(existing)

    body_attrib = {'name': body_name}
    if config.get('mocap', False):
        body_attrib['mocap'] = 'true'

    pos = np.array(config.get('initial_pos', (1.5, 0.0, 0.8)), dtype=float)
    body_attrib['pos'] = ' '.join(f'{value:.6f}' for value in pos)
    body = ET.SubElement(worldbody, 'body', attrib=body_attrib)

    geom_name = config.get('geom_name', f'{body_name}_geom')
    size = np.array(config.get('size', (0.2, 0.15, 0.75)), dtype=float)
    rgba = tuple(float(v) for v in config.get('rgba', (0.8, 0.3, 0.3, 0.7)))
    geom_attrib = {
        'name': geom_name,
        'type': config.get('geom_type', 'box'),
        'size': ' '.join(f'{value:.6f}' for value in size),
        'rgba': ' '.join(f'{value:.3f}' for value in rgba),
        'contype': '0',
        'conaffinity': '0',
        'mass': '0'
    }
    ET.SubElement(body, 'geom', attrib=geom_attrib)

    xml_with_actor = ET.tostring(root, encoding='unicode')
    meta = {
        'body_name': body_name,
        'geom_name': geom_name,
        'initial_pos': pos.copy(),
        'size': size.copy(),
        'rgba': np.array(rgba, dtype=float),
        'bounding_radius': float(np.linalg.norm(size)),
        'is_mocap': bool(config.get('mocap', False)),
        'velocity': np.array(config.get('velocity', (0.0, 0.0, 0.0)), dtype=float),
        'stop_pos': np.array(config.get('stop_pos', pos), dtype=float),
        'label': config.get('label', body_name)
    }
    return xml_with_actor, meta

def run_single_speed(initial_speed: float,
                     scenario_key: str,
                     scenario_cfg: Dict[str, Any],
                     xml_with_actor: str,
                     actor_meta: Dict[str, Any],
                     use_viewer: bool = False):
    """Prepare the model, run one simulation, and collect radius histories."""
    model = mj.MjModel.from_xml_string(xml_with_actor)
    data = mj.MjData(model)
    model.opt.timestep = 0.00005

    humn = myRobot(ub_jnts=np.arange(18, model.nv),
                   left_legjnts=np.arange(6, 12),
                   right_legjnts=np.arange(12, 18),
                   foot_size=foot_size,
                   vel=initial_speed)

    actor_state: Optional[Dict[str, Any]] = None
    actor_initial = None
    actor_velocity = None
    actor_stop = None

    if actor_meta is not None:
        actor_initial = np.array(actor_meta.get('initial_pos', np.zeros(3)), dtype=float)
        actor_velocity = np.array(actor_meta.get('velocity', np.zeros(3)), dtype=float)
        actor_stop = np.array(actor_meta.get('stop_pos', actor_initial), dtype=float)
        actor_state = {
            'scenario_key': scenario_key,
            'scenario_label': scenario_cfg.get('label', scenario_key),
            'body_name': actor_meta.get('body_name'),
            'geom_name': actor_meta.get('geom_name'),
            'bounding_radius': float(actor_meta.get('bounding_radius', 0.2)),
            'is_mocap': bool(actor_meta.get('is_mocap', False)),
            'initial_pos': actor_initial.copy(),
            'current_pos': actor_initial.copy(),
            'velocity': actor_velocity.copy(),
            'stop_pos': actor_stop.copy(),
            'positions': [],
            'clearance_history': [],
            'layer_history': {},
            '_layer_cache': {},
            '_position_last_time': None,
            'zone_transitions': [],
            'config': dict(scenario_cfg)
        }
        actor_state['label'] = actor_meta.get('label', actor_state['scenario_label'])
        humn.safety_actor = actor_state
        humn.safety_human_speed = float(np.linalg.norm(actor_velocity))
    else:
        if hasattr(humn, 'safety_actor'):
            delattr(humn, 'safety_actor')
        humn.safety_human_speed = 0.0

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

    result = {
        "DesData": DesData,
        "ActData": ActData,
        "left_leg_envelope_history": left_leg_envelopes,
        "left_arm_envelope_history": left_arm_envelopes,
        "scenario_key": scenario_key,
        "scenario_label": scenario_cfg.get('label', scenario_key)
    }

    if actor_meta is not None and actor_initial is not None and actor_velocity is not None and actor_stop is not None:
        result['human_config'] = {
            "initial_pos": actor_initial.tolist(),
            "velocity": actor_velocity.tolist(),
            "stop_pos": actor_stop.tolist(),
            "bounding_radius": float(actor_meta.get('bounding_radius', 0.2)),
            "label": actor_meta.get('label', scenario_cfg.get('label', scenario_key)),
            "body_name": actor_meta.get('body_name', ''),
            "geom_name": actor_meta.get('geom_name', ''),
            "is_mocap": bool(actor_meta.get('is_mocap', False))
        }
    else:
        result['human_config'] = None

    if actor_state is not None:
        actor_snapshot = {k: v for k, v in actor_state.items() if k not in {'config'} and not str(k).startswith('_')}
        for key, value in list(actor_snapshot.items()):
            if isinstance(value, np.ndarray):
                actor_snapshot[key] = value.tolist()
            elif isinstance(value, list) and value and isinstance(value[0], np.ndarray):
                actor_snapshot[key] = [item.tolist() for item in value]
            elif isinstance(value, dict):
                actor_snapshot[key] = value
        result['human_state'] = actor_snapshot
        result['human_positions'] = actor_snapshot.get('positions', [])
        result['human_clearance_history'] = actor_snapshot.get('clearance_history', [])
        result['human_layer_history'] = actor_snapshot.get('layer_history', {})
    else:
        result['human_state'] = None

    return result

def plot_results_for_scenario(scenario_key: str, scenario_cfg: Dict[str, Any], results: Dict[float, Dict[str, Any]]):
    scenario_label = scenario_cfg.get('label', scenario_key)
    if not results:
        print(f'No simulation results to plot for {scenario_label}.')
        return

    def get_layer_history(layer_history_dict, candidate_keys):
        for key in candidate_keys:
            entries = layer_history_dict.get(key)
            if entries:
                return entries
        return []

    def extract_layer_arrays(entries):
        if not entries:
            return {
                'time': np.array([], dtype=float),
                'clearance': np.array([], dtype=float),
                'sphere': np.array([], dtype=float),
                'buffer': np.array([], dtype=float),
                'envelope': np.array([], dtype=float),
                'zone': []
            }
        times = np.array([float(item.get('time', 0.0)) for item in entries], dtype=float)
        clearance = np.array([float(item.get('clearance', np.nan)) for item in entries], dtype=float)
        sphere = np.array([float(item.get('sphere_radius', np.nan)) for item in entries], dtype=float)
        buffer = np.array([float(item.get('buffered_boundary', np.nan)) for item in entries], dtype=float)
        envelope = np.array([float(item.get('envelope_radius', np.nan)) for item in entries], dtype=float)
        zones = [item.get('zone', '') for item in entries]
        return {
            'time': times,
            'clearance': clearance,
            'sphere': sphere,
            'buffer': buffer,
            'envelope': envelope,
            'zone': zones
        }

    def compute_zone_share(layer_data):
        zones = []
        times = np.array([], dtype=float)
        if layer_data and isinstance(layer_data.get('time'), np.ndarray):
            times = layer_data['time']
            zones = layer_data.get('zone', [])
        elif layer_data:
            times = np.array(layer_data.get('time', []), dtype=float)
            zones = layer_data.get('zone', [])

        if times.size == 0 or len(zones) == 0:
            return {'near': 0.0, 'mid': 0.0, 'far': 0.0}

        if times.size == 1:
            durations = np.array([1.0], dtype=float)
        else:
            diffs = np.diff(times)
            last_delta = diffs[-1] if diffs.size > 0 else 0.0
            durations = np.append(diffs, last_delta)

        durations = np.where(durations < 0.0, 0.0, durations)
        total = float(np.sum(durations))
        if total <= 0.0:
            return {'near': 0.0, 'mid': 0.0, 'far': 0.0}

        share_accum = {'near': 0.0, 'mid': 0.0, 'far': 0.0}
        for zone, dur in zip(zones, durations):
            if zone in share_accum:
                share_accum[zone] += float(dur)

        return {zone: (share_accum[zone] / total) for zone in share_accum}

    colors = plt.cm.viridis(np.linspace(0, 1, len(results))) if len(results) > 1 else ['C0']

    fig_axis, ax_axis = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_axis.suptitle(f'Axis length vs time ({scenario_label})')
    ax_axis[0].set_ylabel('Leg axis length (m)')
    ax_axis[1].set_ylabel('Arm axis length (m)')
    ax_axis[1].set_xlabel('Time (s)')

    fig_axis_rate, ax_axis_rate = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_axis_rate.suptitle(f'Axis length rates ({scenario_label})')
    ax_axis_rate[0].set_ylabel('Leg axis rate (m/s)')
    ax_axis_rate[1].set_ylabel('Arm axis rate (m/s)')
    ax_axis_rate[1].set_xlabel('Time (s)')

    fig_endpoints, ax_endpoints = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_endpoints.suptitle(f'Endpoint radii vs time ({scenario_label})')
    ax_endpoints[0].set_ylabel('Leg radius (m)')
    ax_endpoints[1].set_ylabel('Arm radius (m)')
    ax_endpoints[1].set_xlabel('Time (s)')

    fig_endpoint_rate, ax_endpoint_rate = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_endpoint_rate.suptitle(f'Endpoint radius rates ({scenario_label})')
    ax_endpoint_rate[0].set_ylabel('Leg radius rate (m/s)')
    ax_endpoint_rate[1].set_ylabel('Arm radius rate (m/s)')
    ax_endpoint_rate[1].set_xlabel('Time (s)')

    fig_snap, ax_snap = plt.subplots(1, 2, figsize=(10, 5))
    ax_snap_leg, ax_snap_arm = ax_snap
    ax_snap_leg.set_title(f'Leg envelope radius profiles ({scenario_label})')
    ax_snap_arm.set_title(f'Arm envelope radius profiles ({scenario_label})')
    ax_snap_leg.set_aspect('auto')
    ax_snap_arm.set_aspect('auto')
    ax_snap_leg.set_xlabel('Axis position along segment (m)')
    ax_snap_leg.set_ylabel('Radius (m)')
    ax_snap_arm.set_xlabel('Axis position along segment (m)')
    ax_snap_arm.set_ylabel('Radius (m)')

    fig_layers, ax_layers = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
    fig_layers.suptitle(f'Layered safety distances ({scenario_label})')
    ax_layers[0].set_ylabel('Leg distance (m)')
    ax_layers[1].set_ylabel('Arm distance (m)')
    ax_layers[1].set_xlabel('Time (s)')

    zone_axes = [ax_layers[0].twinx(), ax_layers[1].twinx()]
    for idx, ax_zone in enumerate(zone_axes):
        ax_zone.set_ylim(-0.5, 2.5)
        ax_zone.set_yticks([0, 1, 2])
        ax_zone.set_yticklabels(['near', 'mid', 'far'])
        ax_zone.set_ylabel('Layer state' if idx == 0 else '')
        ax_zone.grid(False)

    threshold_labels = {
        'leg': {'sphere': False, 'buffer': False, 'envelope': False},
        'arm': {'sphere': False, 'buffer': False, 'envelope': False}
    }

    zone_map = {'near': 0, 'mid': 1, 'far': 2}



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

        layer_state = env.get('layer_state', {})
        sphere_radius = layer_state.get('static_boundary')
        buffer_radius = layer_state.get('buffered_boundary')
        z_min = float(np.min(z_vals)) if z_vals.size else 0.0
        z_max = float(np.max(z_vals)) if z_vals.size else 0.0

        ax.plot(z_vals, r_vals, color=color, label=label)
        ax.plot(z_vals, -r_vals, color=color, alpha=0.7)
        ax.fill_between(z_vals, r_vals, -r_vals, color=color, alpha=0.15)

        if sphere_radius is not None:
            ax.hlines([sphere_radius, -sphere_radius], z_min, z_max, colors=color, linestyles='--', alpha=0.25)
        if buffer_radius is not None:
            ax.hlines([buffer_radius, -buffer_radius], z_min, z_max, colors=color, linestyles=':', alpha=0.25)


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

        layer_history = res.get('human_layer_history', {})
        leg_layer_entries = get_layer_history(layer_history, ['shell_LKP', 'shell_LKN', 'shell_LSP'])
        arm_layer_entries = get_layer_history(layer_history, ['shell_LFA', 'shell_LUA', 'shell_LHA'])
        leg_layer = extract_layer_arrays(leg_layer_entries)
        arm_layer = extract_layer_arrays(arm_layer_entries)

        res['leg_layer_series'] = leg_layer
        res['arm_layer_series'] = arm_layer

        leg_zone_share = compute_zone_share(leg_layer)
        arm_zone_share = compute_zone_share(arm_layer)

        res['leg_zone_share'] = leg_zone_share
        res['arm_zone_share'] = arm_zone_share

        if leg_layer['time'].size > 0:
            ax_layers[0].plot(leg_layer['time'], leg_layer['clearance'], linestyle='-', color=color, alpha=0.85, label=f"{speed:.2f} m/s clearance")
            sphere_label = 'Sphere radius' if not threshold_labels['leg']['sphere'] else None
            buffer_label = 'Ellipsoid major radius' if not threshold_labels['leg']['buffer'] else None
            envelope_label = 'Envelope R_max' if not threshold_labels['leg']['envelope'] else None
            if sphere_label:
                threshold_labels['leg']['sphere'] = True
            if buffer_label:
                threshold_labels['leg']['buffer'] = True
            if envelope_label:
                threshold_labels['leg']['envelope'] = True
            ax_layers[0].plot(leg_layer['time'], leg_layer['sphere'], linestyle='--', color=color, alpha=0.45, label=sphere_label)
            ax_layers[0].plot(leg_layer['time'], leg_layer['buffer'], linestyle=':', color=color, alpha=0.55, label=buffer_label)
            ax_layers[0].plot(leg_layer['time'], leg_layer['envelope'], linestyle='-.', color=color, alpha=0.7, label=envelope_label)
            leg_zone_series = [zone_map.get(z, np.nan) for z in leg_layer['zone']]
            zone_axes[0].step(leg_layer['time'], leg_zone_series, where='post', color=color, alpha=0.4)

        if arm_layer['time'].size > 0:
            ax_layers[1].plot(arm_layer['time'], arm_layer['clearance'], linestyle='-', color=color, alpha=0.85, label=f"{speed:.2f} m/s clearance")
            sphere_label_arm = 'Sphere radius' if not threshold_labels['arm']['sphere'] else None
            buffer_label_arm = 'Ellipsoid major radius' if not threshold_labels['arm']['buffer'] else None
            envelope_label_arm = 'Envelope R_max' if not threshold_labels['arm']['envelope'] else None
            if sphere_label_arm:
                threshold_labels['arm']['sphere'] = True
            if buffer_label_arm:
                threshold_labels['arm']['buffer'] = True
            if envelope_label_arm:
                threshold_labels['arm']['envelope'] = True
            ax_layers[1].plot(arm_layer['time'], arm_layer['sphere'], linestyle='--', color=color, alpha=0.45, label=sphere_label_arm)
            ax_layers[1].plot(arm_layer['time'], arm_layer['buffer'], linestyle=':', color=color, alpha=0.55, label=buffer_label_arm)
            ax_layers[1].plot(arm_layer['time'], arm_layer['envelope'], linestyle='-.', color=color, alpha=0.7, label=envelope_label_arm)
            arm_zone_series = [zone_map.get(z, np.nan) for z in arm_layer['zone']]
            zone_axes[1].step(arm_layer['time'], arm_zone_series, where='post', color=color, alpha=0.4)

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
            leg_zone = leg_envs[snap_idx].get('layer_state', {}).get('zone', 'n/a')
            arm_zone = arm_envs[snap_idx].get('layer_state', {}).get('zone', 'n/a')
            label_time = f"{snap_t:.2f}s"
            leg_label = f"{speed:.2f} m/s @ {label_time} ({leg_zone})" if idx == 0 else None
            arm_label = f"{speed:.2f} m/s @ {label_time} ({arm_zone})" if idx == 0 else None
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
                'R_b_rate_max': float(np.max(np.abs(leg_rate_Rb))) if len(times) > 1 else 0.0,
                'zone_share': leg_zone_share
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
                'R_b_rate_max': float(np.max(np.abs(arm_rate_Rb))) if len(times) > 1 else 0.0,
                'zone_share': arm_zone_share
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
    for ax in ax_layers:
        ax.grid(True, alpha=0.3)
        if ax.get_lines():
            ax.legend(loc='upper right', fontsize='small')
    for ax_zone in zone_axes:
        ax_zone.set_ylim(-0.5, 2.5)
        ax_zone.set_yticks([0, 1, 2])
        ax_zone.set_yticklabels(['near', 'mid', 'far'])

    ax_snap_leg.grid(True, alpha=0.3)
    ax_snap_arm.grid(True, alpha=0.3)
    ax_snap_leg.legend(loc='upper right', fontsize='small')
    ax_snap_arm.legend(loc='upper right', fontsize='small')

    fig_axis.tight_layout(rect=(0, 0, 1, 0.98))
    fig_axis_rate.tight_layout(rect=(0, 0, 1, 0.98))
    fig_endpoints.tight_layout(rect=(0, 0, 1, 0.98))
    fig_endpoint_rate.tight_layout(rect=(0, 0, 1, 0.98))
    fig_layers.tight_layout(rect=(0, 0, 1, 0.98))
    fig_snap.tight_layout(rect=(0, 0, 1, 0.98))
    plt.show()

    print()
    print(f'Summary statistics (Lacevic danger zones) - {scenario_label}')
    for row in summary_rows:
        speed = row['speed']
        leg = row['leg']
        arm = row['arm']
        leg_zone = leg.get('zone_share', {})
        arm_zone = arm.get('zone_share', {})
        leg_zone_fmt = f"{leg_zone.get('near', 0.0):.0%}/{leg_zone.get('mid', 0.0):.0%}/{leg_zone.get('far', 0.0):.0%}"
        arm_zone_fmt = f"{arm_zone.get('near', 0.0):.0%}/{arm_zone.get('mid', 0.0):.0%}/{arm_zone.get('far', 0.0):.0%}"
        print(
            f"  {speed:.2f} m/s -> "
            f"leg axis mean {leg['axis_mean']:.4f} m (max {leg['axis_max']:.4f} m, |dL_axis/dt| max {leg['axis_rate_max']:.4f} m/s), "
            f"end radii mean [{leg['R_a_mean']:.4f}, {leg['R_b_mean']:.4f}] m (|dR_a/dt| max {leg['R_a_rate_max']:.4f} m/s, |dR_b/dt| max {leg['R_b_rate_max']:.4f} m/s), "
            f"R_max mean {leg['R_max_mean']:.4f} m (max {leg['R_max_max']:.4f} m, |dR_max/dt| max {leg['R_max_rate_max']:.4f} m/s); "
            f"arm axis mean {arm['axis_mean']:.4f} m (max {arm['axis_max']:.4f} m, |dL_axis/dt| max {arm['axis_rate_max']:.4f} m/s), "
            f"end radii mean [{arm['R_a_mean']:.4f}, {arm['R_b_mean']:.4f}] m (|dR_a/dt| max {arm['R_a_rate_max']:.4f} m/s, |dR_b/dt| max {arm['R_b_rate_max']:.4f} m/s), "
            f"R_max mean {arm['R_max_mean']:.4f} m (max {arm['R_max_max']:.4f} m, |dR_max/dt| max {arm['R_max_rate_max']:.4f} m/s); "
            f"leg zones near/mid/far {leg_zone_fmt}, arm zones {arm_zone_fmt}"
        )


def main():
    scenario_results: Dict[str, Dict[float, Dict[str, Any]]] = {}
    any_results = False

    if INCLUDE_HUMAN_ACTOR:
        scenario_iter = [
            (key, cfg)
            for key, cfg in SCENARIO_CONFIGS.items()
            if not ENABLED_SCENARIOS or key in ENABLED_SCENARIOS
        ]
    else:
        scenario_iter = [('baseline', {'label': 'Baseline (no human actor)'})]

    for scenario_key, scenario_cfg in scenario_iter:
        scenario_label = scenario_cfg.get('label', scenario_key)
        results: Dict[float, Dict[str, Any]] = {}

        for speed in speed_sweep:
            print(f"\n=== Running {scenario_label} at {speed:.2f} m/s ===")

            if INCLUDE_HUMAN_ACTOR:
                xml_with_actor, actor_meta = with_human_actor_xml(BASE_SCENE_XML, scenario_cfg)
            else:
                xml_with_actor = BASE_SCENE_XML
                actor_meta = None

            use_viewer = (
                show_viewer_speed is not None
                and (show_viewer_scenario is None or scenario_key == show_viewer_scenario)
                and abs(speed - show_viewer_speed) < 1e-6
            )

            res = run_single_speed(
                speed,
                scenario_key,
                scenario_cfg,
                xml_with_actor,
                actor_meta,
                use_viewer=use_viewer
            )
            results[speed] = res

            if save_results_to_mat:
                mat_name = f"myPyData_{scenario_key}_{speed:.2f}.mat"
                scipy.io.savemat(
                    mat_name,
                    {
                        "DesData": np.array(res["DesData"], dtype=object),
                        "ActData": np.array(res["ActData"], dtype=object)
                    }
                )

        scenario_results[scenario_key] = results

        if INCLUDE_HUMAN_ACTOR:
            for speed, res in sorted(results.items()):
                human_state = res.get('human_state') or {}
                transitions = human_state.get('zone_transitions', []) if isinstance(human_state, dict) else []
                if transitions:
                    print(f"    Zone transitions at {speed:.2f} m/s:")
                    for entry in transitions:
                        geom = entry.get('geom', 'unknown')
                        zone = entry.get('zone', 'unknown')
                        t_stamp = entry.get('time', 0.0)
                        clearance = entry.get('clearance', float('nan'))
                        print(f"      t={t_stamp:.2f}s geom={geom} -> {zone} (clearance={clearance:.3f} m)")

        if results:
            any_results = True
            plot_results_for_scenario(scenario_key, scenario_cfg, results)
        else:
            print(f"No simulation data collected for {scenario_label}.")

    if not any_results:
        print('No simulation results to plot.')





if __name__ == '__main__':
    main()
