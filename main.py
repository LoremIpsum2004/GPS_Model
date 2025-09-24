from pprint import pprint
import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

m0 = 13.986004418 * (10 ** 14)
alpha = 1 / 298.25784
Ru = 7.2921158554 * (10 ** (-5))

times = [int(x) for x in np.linspace(0, 43200, 73)]

Mt = [list() for x in range(32)] # По списку для каждого спутника, в котором по 72 значения (для каждого шага)

def parse_gps_almanac(filename):
    satellites = []
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('05 08 2025'):  # Skip header lines
            i += 1
            continue
        # Parse line 2: satellite parameters part 1
        fields2 = line.split()
        if len(fields2) != 11:
            raise ValueError(f"Invalid number of fields in line {i+1}: expected 11, got {len(fields2)}")
        
        prn = int(fields2[0])
        health = int(fields2[1])
        gps_week = int(fields2[2])
        toa = int(fields2[3])
        almanac_day = int(fields2[4])
        almanac_month = int(fields2[5])
        almanac_year = int(fields2[6])
        almanac_time = float(fields2[7])
        delta_t = float(fields2[8])
        dot_delta_t = float(fields2[9])
        dot_omega = float(fields2[10])
        
        # Move to next line (line 3: satellite parameters part 2)
        i += 1
        if i >= len(lines):
            raise ValueError("Unexpected end of file: missing parameter line")
        line3 = lines[i].strip()
        fields3 = line3.split()
        if len(fields3) != 6:
            raise ValueError(f"Invalid number of fields in line {i+1}: expected 6, got {len(fields3)}")
        
        omega0 = float(fields3[0])
        i_inclination = float(fields3[1])
        w_perigee = float(fields3[2])
        e_eccentricity = float(fields3[3])
        sqrt_a = float(fields3[4])
        m0_anom = float(fields3[5])
        
        # Create dictionary for the satellite
        sat = {
            'PRN': prn,                         # Номер PRN
            'health': health,                   # Обобщенный признак здоровья
            'GPS_week': gps_week,               # Неделя GPS (альманаха)
            'toa': toa,                         # Время недели (альманаха), c
            'almanac_day': almanac_day,         # Число
            'almanac_month': almanac_month,     # Месяц
            'almanac_year': almanac_year,       # Год
            'almanac_time': almanac_time,       # Время Альманаха, c
            'delta_t': delta_t,                 # Поправка времени КА GPS относительно системного времени, с
            'dot_delta_t': dot_delta_t,         # Скорость поправки времени КА GPS относительно системного времени, с/с
            'dot_Omega': dot_omega * math.pi,   # Скорость долготы узла, рад/с

            'Omega0': omega0 * math.pi,                   # Долгота узла, рад
            'i': i_inclination * math.pi,                 # I - наклонение, рад
            'w': w_perigee * math.pi,                     # w - аргумент перигея, рад
            'e': e_eccentricity,                # E - эксцентриситет
            'sqrt_A': sqrt_a,                   # Корень из большой полуоси, м**0.5
            'M0': m0_anom * math.pi                       # M0 - средняя аномалия, рад
        }
        satellites.append(sat)
        i += 1
    
    return satellites

def norm(val):
    normalized = val % (2 * math.pi)
    if normalized < 0:
        normalized += 2 * math.pi
    return normalized

def iter(i, s):
    dt = times[i + 1]
    sat = satellites[s]
    a = sat['sqrt_A'] ** 2
    n = math.sqrt(m0 / a ** 3)

    if i == 0:
        M = sat['M0']
    else:
        M = norm(sat['M0'] + dt * n)
    Mt[s].append(M)
    E = M

    for x in range(5):
        E = E - (E - sat['e'] * math.sin(E) - M) / (1 - sat['e'] * math.cos(E))

    vt = 2 * math.atan2(math.sqrt(1 + sat['e']) * math.sin(E / 2), math.sqrt(1 - sat['e']) * math.cos(E / 2))

    u = vt + sat['w']

    rct = a * (1 - sat['e'] * math.cos(E))

    tk = times[i]
    Omega_k = sat['Omega0'] + (sat['dot_Omega']) * dt

    risk = np.array([
        rct * (math.cos(u) * math.cos(Omega_k) - math.sin(u) * math.cos(sat['i']) * math.sin(Omega_k)),
        rct * (math.cos(u) * math.sin(Omega_k) - math.sin(u) * math.cos(sat['i']) * math.cos(Omega_k)),
        rct * math.sin(u) * math.sin(sat['i'])
    ])

    t = times[i]
    A = np.array([
        [math.cos(Ru * t), -math.sin(Ru * t), 0],
        [math.sin(Ru * t), math.cos(Ru * t), 0],
        [0, 0, 1]
    ])
    A = np.linalg.inv(A)
    rdgsk = np.dot(A, risk)
    positions[s].append(risk)

satellites = parse_gps_almanac('mcct_250805.agp')

positions = [[] for _ in range(len(satellites))]

for i in range(72):
    for s in range(len(satellites)):
        iter(i, s)

# Визуализация
R_EARTH = 6371000  # m

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# Земля
u, v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
x = R_EARTH * np.cos(u) * np.sin(v)
y = R_EARTH * np.sin(u) * np.sin(v)
z = R_EARTH * np.cos(v)
ax.plot_surface(x, y, z, color='blue', alpha=0.3)

# Орбиты
for s in range(len(positions)):
    pos = np.array(positions[s])
    ax.plot(pos[:,0], pos[:,1], pos[:,2], color='black', alpha=0.5, linewidth=1)

# Точки спутников для анимации
points = []
for sat in satellites:
    point, = ax.plot([], [], [], 'o', markersize=5, label=f"PRN {sat['PRN']}")
    points.append(point)

ax.set_xlim(-3e7, 3e7)
ax.set_ylim(-3e7, 3e7)
ax.set_zlim(-3e7, 3e7)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('GPS Satellites Orbits and Movement')
ax.set_box_aspect([1, 1, 1])

def init():
    for point in points:
        point.set_data([], [])
        point.set_3d_properties([])
    return points

num_points = len(positions[0])
def animate(frame):
    for i, point in enumerate(points):
        pos = positions[i][frame % num_points]
        point.set_data([pos[0]], [pos[1]])
        point.set_3d_properties([pos[2]])
    return points

ani = FuncAnimation(fig, animate, frames=num_points * 2, init_func=init, interval=50, blit=False)

plt.show()