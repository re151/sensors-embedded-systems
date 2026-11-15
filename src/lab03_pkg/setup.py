from setuptools import find_packages, setup

package_name = 'lab03_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='renan',
    maintainer_email='renan.lopesrica@gmail.com',
    description='TODO: Controller for the robot using Extended Kalman Filter',
    license='Apache License 2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ekf = lab03_pkg.EKF:main',
            'ext_ekf = lab03_pkg.Extended_EKF:main'
        ],
    },
)
