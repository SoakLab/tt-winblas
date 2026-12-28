# find_package(tt_winblas) gives the library tt_winblas::tt_winblas, and BLAS_LIBRARIES and LAPACK_LIBRARIES for projects that
# take these. tt_winblas.dll and tt_winblas_host.dll have to be beside the program or in PATH.
get_filename_component(tt_winblas_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT TARGET tt_winblas::tt_winblas)
    add_library(tt_winblas::tt_winblas SHARED IMPORTED)
    set_target_properties(tt_winblas::tt_winblas PROPERTIES
        IMPORTED_LOCATION "${tt_winblas_root}/bin/tt_winblas.dll"
        IMPORTED_IMPLIB "${tt_winblas_root}/lib/tt_winblas.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${tt_winblas_root}/include")
endif()
set(BLAS_LIBRARIES tt_winblas::tt_winblas)
set(LAPACK_LIBRARIES tt_winblas::tt_winblas)
set(tt_winblas_FOUND TRUE)
