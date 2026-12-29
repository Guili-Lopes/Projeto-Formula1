"""
src/f1_prediction/data/drivers.py
=================================
Responsabilidade única: ligar o nome do piloto nos CSVs à sigla de três letras.
"""

DRIVER_ABBREV: dict[str, str] = {
    'Max Verstappen':     'VER', 'Sergio Perez':       'PER',
    'Lewis Hamilton':     'HAM', 'George Russell':     'RUS',
    'Charles Leclerc':    'LEC', 'Carlos Sainz':       'SAI',
    'Lando Norris':       'NOR', 'Oscar Piastri':      'PIA',
    'Fernando Alonso':    'ALO', 'Lance Stroll':       'STR',
    'Esteban Ocon':       'OCO', 'Pierre Gasly':       'GAS',
    'Valtteri Bottas':    'BOT', 'Guanyu Zhou':        'ZHO',
    'Yuki Tsunoda':       'TSU', 'Daniel Ricciardo':   'RIC',
    'Liam Lawson':        'LAW', 'Kevin Magnussen':    'MAG',
    'Nico Hulkenberg':    'HUL', 'Alexander Albon':    'ALB',
    'Logan Sargeant':     'SAR', 'Franco Colapinto':   'COL',
    'Oliver Bearman':     'BEA', 'Jack Doohan':        'DOO',
    'Kimi Antonelli':     'ANT', 'Gabriel Bortoleto':  'BOR',
    'Isack Hadjar':       'HAD', 'Sebastian Vettel':   'VET',
    'Kimi Raikkönen':     'RAI', 'Kimi Räikkönen':     'RAI',
    'Romain Grosjean':    'GRO', 'Antonio Giovinazzi': 'GIO',
    'Daniil Kvyat':       'KVY', 'Nicholas Latifi':    'LAT',
    'Mick Schumacher':    'MSC', 'Nikita Mazepin':     'MAZ',
    'Robert Kubica':      'KUB', 'Nyck de Vries':      'DEV',
    'Nyck De Vries':      'DEV', 'Zhou Guanyu':        'ZHO',
    'Theo Pourchaire':    'POU', 'Jack Aitken':        'AIT',
    'Pietro Fittipaldi':  'FIT',
}
