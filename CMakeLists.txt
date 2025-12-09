cmake_minimum_required(VERSION 4.0)
project(panorama)

set(CMAKE_CXX_STANDARD 26)

find_package(Qt6 REQUIRED COMPONENTS Core Widgets)

qt6_standard_project_setup()

qt6_add_executable(FileDialogExample main.cpp)

add_executable(panorama main.cpp)

find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)

pkg_check_modules(HDF5 REQUIRED hdf5)

include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(include)

link_directories(/usr/lib)

target_link_libraries(panorama
        Qt6::Core
        Qt6::Widgets
        Qt6::Gui
        ${OpenCV_LIBS}
)