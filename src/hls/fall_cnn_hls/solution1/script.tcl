############################################################
## This file is generated automatically by Vitis HLS.
## Please DO NOT edit it.
## Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
## Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
############################################################
open_project fall_cnn_hls
set_top fall_cnn
add_files fall_cnn_hls/src/biases.h
add_files fall_cnn_hls/src/fall_cnn.cpp
add_files fall_cnn_hls/src/fall_cnn.h
add_files fall_cnn_hls/src/weights.h
add_files -tb fall_cnn_hls/src/hls_testbench_batch.cpp
open_solution "solution1" -flow_target vivado
set_part {xc7z020-clg400-1}
create_clock -period 8 -name default
config_export -format ip_catalog -output C:/Users/jmmat/Documents -rtl verilog
config_cosim -tool xsim
source "./fall_cnn_hls/solution1/directives.tcl"
csim_design -clean
csynth_design
cosim_design -tool xsim
export_design -rtl verilog -format ip_catalog -output C:/Users/jmmat/Documents
