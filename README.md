# CUDA-CC-1.1-Playground
CUDA files for CC 1.1 (2008 NVIDIA) systems. No double precision. Just fun.

Need CUDA toolkit. For actually running on CC 1.1 the highest you can go is 5.5 but I recommend 4.2.

## Compile the regular versions

`nvcc -arch=sm_11 -c filename.cu -o filename`

## Compile with OpenGL versions

First install glut libraries

Debian/Ubuntu:

`sudo apt install freeglut3-dev`

RHEL/CentOS/Rocky/Alma:

Modern
`sudo dnf install freeglut-devel`

Older
`sudo yum install freeglut-devel`

Arch:

`sudo pacman -S freeglut`

SUSE:

`sudo zypper install freeglut-devel`

MacOS:

`brew install freeglut`

To compile:

`nvcc -arch=sm_11 -c filename.cu -o filename -lGL -lGLU -lglut -lm`
