# qwengine_engine: the public Engine (include/qwengine/engine.h) over the model runtime.
include(${CMAKE_CURRENT_SOURCE_DIR}/speculation.cmake)

add_library(qwengine_engine STATIC
  engine.cpp
  kv_pool.cpp
  session.cpp
)
qwengine_internal_includes(qwengine_engine)
target_include_directories(qwengine_engine PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(qwengine_engine
  PUBLIC qwengine_text Threads::Threads
  PRIVATE qwengine_model qwengine_speculation spdlog::spdlog CUDA::cudart)
