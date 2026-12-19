idf_component_register(SRCS "main.c" "lcd.c" "keyboard.c" "joystick.c" "splash.c" "../llm/gbot.c"
                       INCLUDE_DIRS "." "../llm"
                       REQUIRES esp_adc esp_driver_spi esp_driver_gpio esp_driver_usb_serial_jtag
                                esp_partition esp_psram esp_timer heap)

set_source_files_properties("../llm/gbot.c" PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_LIST_DIR}/gb_port.h")

# Model to put on the board. Change it here (300k, 1m, 3m or 6m), then build and flash.
set(GBOT_MODEL "6m")
esptool_py_flash_to_partition(flash "model" "${PROJECT_DIR}/training/model_${GBOT_MODEL}.bin")
