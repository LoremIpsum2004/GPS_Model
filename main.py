from pprint import pprint
import numpy as np
import math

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
        m0 = float(fields3[5])
        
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
            'dot_Omega': dot_omega,             # Скорость долготы узла, полуциклы/с

            'Omega0': omega0,                   # Долгота узла, полуциклы
            'i': i_inclination,                 # I - наклонение, полуциклы
            'w': w_perigee,                     # w - аргумент перигея, полуциклы
            'e': e_eccentricity,                # E - эксцентриситет
            'sqrt_A': sqrt_a,                   # Корень из большой полуоси, м**0.5
            'M0': m0                            # M0 - средняя аномалия, полуциклы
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
    dt = times[i + 1] - times[i]
    sat = satellites[s]

    if i == 0:
        M = sat['M0']
    else:
        M = norm(sat['M0'] + dt * math.sqrt(m0 / (alpha ** 3)))
    Mt[s].append(M)
    E = M

    for x in range(5):
        E = E - (E - sat['e'] * math.sin(E) - M) / (1 - sat['e'] * math.cos(E))

    vt = 2 * math.atan2(math.sqrt(1 + sat['e']) * math.sin(E / 2), math.sqrt(1 - sat['e']) * math.cos(E / 2))

    rct = alpha * (1 - sat['e'] * math.cos(E))

    risk = np.array([
        rct * (math.cos(vt) * math.cos(sat['Omega0']) - math.sin(sat['w']) * math.cos(sat['i']) * math.sin(sat['Omega0'])),
        rct * (math.cos(vt) * math.sin(sat['Omega0']) - math.sin(sat['w']) * math.cos(sat['i']) * math.cos(sat['Omega0'])),
        rct * math.sin(sat['w']) * math.sin(sat['i'])
    ])

    t = i * 600
    A = np.array([
        [math.cos(Ru * t), (-1) * math.sin(Ru * t), 0],
        [math.sin(Ru * t), math.cos(Ru * t), 0],
        [0, 0, 1]
    ])
    A = np.linalg.inv(A)
    rdgsk = np.dot(A, risk)
    print(rdgsk)

satellites = parse_gps_almanac('mcct_250805.agp')

for i in range(72):
    for s in range(len(satellites)):
        iter(i, s)
    # print(i * 600)