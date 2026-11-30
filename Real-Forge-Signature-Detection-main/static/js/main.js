$(document).ready(function () {
    // Initialize elements
    $('.image-section').hide();
    $('.loader').hide();
    $('#result').hide();

    // Function: Show image preview after upload
    function readURL(input) {
        if (input.files && input.files[0]) {
            var reader = new FileReader();
            reader.onload = function (e) {
                $('#imagePreview').css('background-image', 'url(' + e.target.result + ')');
                $('#imagePreview').hide();
                $('#imagePreview').fadeIn(650);
            };
            reader.readAsDataURL(input.files[0]);
        }
    }

    // When an image is selected
    $("#imageUpload").change(function () {
        $('.image-section').show();
        $('#btn-predict').show();
        $('#result').text('');
        $('#result').hide();
        readURL(this);
    });

    // When Predict button is clicked
    $('#btn-predict').click(function () {
        var form_data = new FormData($('#upload-file')[0]);

        // Show loading spinner
        $(this).hide();
        $('.loader').show();

        // AJAX request to Flask /predict route
        $.ajax({
            type: 'POST',
            url: '/predict',
            data: form_data,
            contentType: false,
            cache: false,
            processData: false,
            success: function (response) {
                // Hide loader and show result
                $('.loader').hide();
                $('#btn-predict').show();
                $('#result').fadeIn(600);
                $('#result').text('Result: ' + response);
                console.log('Prediction successful:', response);
            },
            error: function (xhr, status, error) {
                $('.loader').hide();
                $('#btn-predict').show();
                alert('Error while making prediction. Please try again.');
                console.error('Error details:', error);
            }
        });
    });
});
