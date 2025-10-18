from pprint import pprint
import numpy as np
import math
import matplotlib.pyplot as plt
import random
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

mu0 = 13.986004418 * (10 ** 14)
alpha = 1 / 298.25784 # Сжатие земного эллипсоида
Ru = 7.2921158554 * (10 ** (-5))
R_EARTH = 6371000  # m
Rz = 6371449.1 # Большая полуось общеземного эллипсоида [м]
gamma = math.radians(7)

dt_pr_c = 1.5
dro_pr = 3

# [0, 600, 1200, ...]
times = [int(x) for x in np.linspace(0, 43200, 73)]

# По списку для каждого спутника, в котором по 72 значения (для каждого шага)
Mt = [list() for x in range(32)]
visible = [list() for x in range(32)]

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
        if line.startswith('05 08 2025'):  # Пропуск 1-ых строк
            i += 1
            continue
        # Строка 2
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
        
        # Строка 3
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
        
        # Словарь для спутников
        sat = {
            'PRN': prn,                         # Номер PRN
            'health': health,                   # Обобщенный признак здоровья
            'GPS_week': gps_week,               # Неделя GPS (альманаха)
            'toa': toa,                         # Время недели GPS (альманаха), c
            'almanac_day': almanac_day,         # Число
            'almanac_month': almanac_month,     # Месяц
            'almanac_year': almanac_year,       # Год
            'almanac_time': almanac_time,       # Время Альманаха, c
            'delta_t': delta_t,                 # Поправка времени КА GPS относительно системного времени, с
            'dot_delta_t': dot_delta_t,         # Скорость поправки времени КА GPS относительно системного времени, с/с
            'dot_Omega': dot_omega * math.pi,   # Скорость долготы узла, рад/с

            'Omega0': omega0 * math.pi,         # Долгота узла, рад
            'i': i_inclination * math.pi,       # I - наклонение, рад
            'w': w_perigee * math.pi,           # w - аргумент перигея, рад
            'e': e_eccentricity,                # E - эксцентриситет
            'sqrt_A': sqrt_a,                   # Корень из большой полуоси, м**0.5
            'M0': m0_anom * math.pi             # M0 - средняя аномалия, рад
        }
        satellites.append(sat)
        i += 1
    
    return satellites

def norm(val):
    normalized = val % (2 * math.pi)
    if normalized < 0:
        normalized += 2 * math.pi
    return normalized

def geo_to_dgsk(B, L, H=0):
    e2 = 2 * alpha - alpha ** 2
    a = Rz
    N = a / math.sqrt(1 - e2 * (math.sin(B) ** 2))
    
    res = np.array([
        (N + H) * math.cos(B) * math.cos(L),
        (N + H) * math.cos(B) * math.sin(L),
        ((1 - e2) * N + H) * math.sin(B)
    ])

    return res

# Точка наблюдателя (Сосновоборск) в ДГСК
moscow_lat = math.radians(56.12)  # Преобразуем в радианы для geo_to_dgsk
moscow_lon = math.radians(93.34)  # Преобразуем в радианы для geo_to_dgsk
moscow_pos_dgsk = geo_to_dgsk(moscow_lat, moscow_lon)
R = math.sqrt(moscow_pos_dgsk[0]**2 + moscow_pos_dgsk[1]**2 + moscow_pos_dgsk[2]**2)
Rg = math.sqrt(moscow_pos_dgsk[0]**2 + moscow_pos_dgsk[1]**2)
Axn = np.array([
    [(-1) * moscow_pos_dgsk[1] / Rg, moscow_pos_dgsk[0] / Rg, 0],
    [(-1) * moscow_pos_dgsk[0] * moscow_pos_dgsk[2] / (Rg * R), (-1) * moscow_pos_dgsk[1] * moscow_pos_dgsk[2] / (Rg * R), Rg / R],
    [moscow_pos_dgsk[0] / R, moscow_pos_dgsk[1] / R, moscow_pos_dgsk[2] / R]
])

def iter(i, s):
    dt = times[i]
    sat = satellites[s]
    a = sat['sqrt_A'] ** 2
    sqr = math.sqrt(mu0 / a ** 3)

    if i == 0:
        M = sat['M0']
    else:
        M = norm(sat['M0'] + dt * sqr)
    Mt[s].append(M)

    E = M
    for _ in range(5):
        E = E - (E - sat['e'] * math.sin(E) - M) / (1 - sat['e'] * math.cos(E))

    vt = 2 * math.atan2(math.sqrt(1 + sat['e']) * math.sin(E / 2), math.sqrt(1 - sat['e']) * math.cos(E / 2))

    rct = a * (1 - sat['e'] * math.cos(E))

    Omega_k = sat['Omega0'] + (sat['dot_Omega']) * dt
    u = vt + sat['w']
    risk = np.array([
        rct * (math.cos(u) * math.cos(Omega_k) - math.sin(u) * math.cos(sat['i']) * math.sin(Omega_k)),
        rct * (math.cos(u) * math.sin(Omega_k) - math.sin(u) * math.cos(sat['i']) * math.cos(Omega_k)),
        rct * math.sin(u) * math.sin(sat['i'])
    ])

    A = np.array([
        [math.cos(Ru * dt), -math.sin(Ru * dt), 0],
        [math.sin(Ru * dt), math.cos(Ru * dt), 0],
        [0, 0, 1]
    ])
    A = np.linalg.inv(A)
    rdgsk = np.dot(A, risk)

    r_nka_prm = rdgsk - moscow_pos_dgsk

    dist = np.linalg.norm(r_nka_prm)
    dist += dt_pr_c + random.uniform(-dro_pr, dro_pr)
    distances[s].append(dist)

    r_sr_x = np.dot(Axn, r_nka_prm)


    if Rg == 0:
        print("WARNING!!! RG = 0!!!")

    sinEl = r_sr_x[2] / math.sqrt(r_sr_x[0]**2 + r_sr_x[1]**2 + r_sr_x[2]**2)
    cosEl = math.sqrt(1 - sinEl**2)
    if sinEl == 1:
        El = math.pi / 2
    else:
        El = math.atan(sinEl / cosEl)

    if r_sr_x[1] == 0 and r_sr_x[0] > 0:
        Az = math.pi / 2
    elif r_sr_x[1] == 0 and r_sr_x[0] < 0:
        Az = 3 * math.pi / 2
    else:
        Az = math.atan(r_sr_x[0] / r_sr_x[1])
    if r_sr_x[1] < 0 or (r_sr_x[1] > 0 and r_sr_x[0] < 0):
        Az += math.pi

    vis = El > gamma and sat['health'] == 0
    visible[s].append(vis)

    positions[s].append(risk)

# Географические координаты в декартовы
def geographic_to_cartesian(lat, lon, alt=0):
    # Преобразование градусов в радианы
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    
    # Вычисление декартовых координат
    x = (R_EARTH + alt) * math.cos(lat_rad) * math.cos(lon_rad)
    y = (R_EARTH + alt) * math.cos(lat_rad) * math.sin(lon_rad)
    z = (R_EARTH + alt) * math.sin(lat_rad)
    
    return np.array([x, y, z])

satellites = parse_gps_almanac('mcct_250805.agp')

positions = [[] for _ in range(len(satellites))]
distances = [[] for _ in range(len(satellites))]

for i in range(73):
    for s in range(len(satellites)):
        iter(i, s)

# Визуализация
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# Земля
u, v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
x = R_EARTH * np.cos(u) * np.sin(v)
y = R_EARTH * np.sin(u) * np.sin(v)
z = R_EARTH * np.cos(v)
ax.plot_surface(x, y, z, color='lightblue', alpha=0.3, edgecolor='black', linewidth=0.1)

# Орбиты
for s in range(len(positions)):
    pos = np.array(positions[s])
    ax.plot(pos[:,0], pos[:,1], pos[:,2], color='black', alpha=0.5, linewidth=1)

ax.scatter([moscow_pos_dgsk[0]], [moscow_pos_dgsk[1]], [moscow_pos_dgsk[2]], 
          facecolors='none', edgecolors='red', s=50, linewidth=1.3, label='Moscow')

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

# Отрисовка графика количества видимых НКА
num_visible = []
for i in range(len(times)):
    count = sum(visible[s][i] for s in range(len(satellites)))
    num_visible.append(count)

plt.figure()
plt.plot(times, num_visible, marker='o')
plt.xlabel('Время (с)')
plt.ylabel('Количество видимых НКА')
plt.title('Количество видимых НКА за 12 часов с шагом 10 минут')
plt.grid(True)
plt.show()

# Отрисовка графика дальностей для любых пяти НКА
selected_sats = range(5)  # Первые пять спутников
plt.figure()
for s in selected_sats:
    visible_distances = np.array(distances[s]) / 1000
    for i in range(len(times)):
        if not visible[s][i]:
            visible_distances[i] = np.nan
    plt.plot(times, visible_distances, label=f"PRN {satellites[s]['PRN']}")
plt.xlabel('Время (с)')
plt.ylabel('Дальность (км)')
plt.title('Дальности до пяти НКА за 12 часов с шагом 10 минут')
plt.legend()
plt.grid(True)
plt.show()