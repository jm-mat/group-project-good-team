## Zybo Z7-20 constraints for top_zybo_fall_cnn.
## UART is assigned to PMOD JA because the onboard USB-UART bridge is connected
## to the Zynq processing system, not directly to PL logic.

## 125 MHz PL clock
set_property -dict { PACKAGE_PIN K17 IOSTANDARD LVCMOS33 } [get_ports {sys_clk_125}]
create_clock -add -name sys_clk_125 -period 8.000 -waveform {0.000 4.000} [get_ports {sys_clk_125}]

## BTN0: active-high reset input
set_property -dict { PACKAGE_PIN K18 IOSTANDARD LVCMOS33 } [get_ports {rst_btn}]

## User LEDs
set_property -dict { PACKAGE_PIN M14 IOSTANDARD LVCMOS33 } [get_ports {led[0]}]
set_property -dict { PACKAGE_PIN M15 IOSTANDARD LVCMOS33 } [get_ports {led[1]}]
set_property -dict { PACKAGE_PIN G14 IOSTANDARD LVCMOS33 } [get_ports {led[2]}]
set_property -dict { PACKAGE_PIN D18 IOSTANDARD LVCMOS33 } [get_ports {led[3]}]

## PL UART on PMOD JA
## Connect an external 3.3 V USB-UART adapter:
## adapter TX -> JA1 / uart_rx_i
## adapter RX -> JA2 / uart_tx_o
## adapter GND -> board GND
set_property -dict { PACKAGE_PIN N15 IOSTANDARD LVCMOS33 } [get_ports {uart_rx_i}]
set_property -dict { PACKAGE_PIN L14 IOSTANDARD LVCMOS33 } [get_ports {uart_tx_o}]

## Optional I/O timing constraints for the external UART.
set_input_delay  -clock [get_clocks sys_clk_125] 2.0 [get_ports {uart_rx_i}]
set_output_delay -clock [get_clocks sys_clk_125] 2.0 [get_ports {uart_tx_o}]
