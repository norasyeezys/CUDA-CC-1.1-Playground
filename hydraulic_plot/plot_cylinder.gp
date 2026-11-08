# plot_cylinder.gp
# Gnuplot script for hydraulic cylinder simulation results
#
# Usage: gnuplot plot_cylinder.gp
# (after running: ./cylinder_sim > cylinder_data.txt)

set terminal pngcairo size 1200,800 enhanced font 'Helvetica,12'
set output 'cylinder_response.png'

set multiplot layout 3,1 title "Single Hydraulic Cylinder Response\n25mm bore, 50mm stroke, 500g mass" font 'Helvetica,14'

set style line 1 lc rgb '#0060ad' lt 1 lw 2
set style line 2 lc rgb '#dd181f' lt 1 lw 2
set style line 3 lc rgb '#00a000' lt 1 lw 2

set grid
set key top right

# Position
set xlabel ''
set ylabel 'Position [mm]'
set title 'Piston Position'
plot 'cylinder_data.txt' using 1:2 with lines ls 1 notitle

# Velocity  
set xlabel ''
set ylabel 'Velocity [mm/s]'
set title 'Piston Velocity'
plot 'cylinder_data.txt' using 1:3 with lines ls 2 notitle

# Pressure
set xlabel 'Time [s]'
set ylabel 'Pressure [kPa]'
set title 'Chamber Pressure'
plot 'cylinder_data.txt' using 1:4 with lines ls 3 notitle

unset multiplot

print "Plot saved to cylinder_response.png"
