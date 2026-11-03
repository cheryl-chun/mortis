#include <armadillo>
#include <iostream>

int main() {
    using namespace arma;

    arma::fmat a1 = 
        "1,2,3;"
        "4,5,6;"
        "7,8,9;";

    arma::fmat a2 = a1;
    std::cout << a2 * a1 << std::endl;

    return 0;
}